// Integrated LearnOpenGL-style renderer with Delaunay-based terrain mesh

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <stb_image.h>

#include <thread>
#include <chrono>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "../includes/learnopengl/filesystem.h"
#include "../includes/learnopengl/shader_m.h"

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <map>

#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <opencv2/features2d.hpp>  // ORB
#include <filesystem>
#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <limits>
namespace fs = std::filesystem;
// Which terrain + dataset to use. Set from the command line (--map 1|2, default 2).
bool map1 = false;
bool map2 = true;

struct Correspondence { glm::vec3 object; cv::Point2f image; };
std::vector<Correspondence> correspondences;
std::vector<glm::vec3> pairedObjectPoints;    // aligned 3D list (optional)
std::vector<cv::Point2f> pairedImagePoints;   // aligned 2D list (optional)
const char* CORR_FILE = "correspondences2.csv";



glm::vec3 pendingLeft;      bool hasPendingLeft  = false;  // 3D
cv::Point2f pendingRight;   bool hasPendingRight = false;  // 2D (right viewport pixels)

bool g_readOnlyData = false; // test runs: never write to the dataset CSV

void appendCorrespondence(const glm::vec3& object, const cv::Point2f& image) {
    if(map1){
    CORR_FILE = "correspondences1.csv";
    }
    correspondences.push_back({object, image});
    pairedObjectPoints.push_back(object);
    pairedImagePoints.push_back(image);
    if (g_readOnlyData) return;
    std::ofstream ofs(CORR_FILE, std::ios::app);
    if (!ofs) { std::cerr << "ERROR: cannot open " << CORR_FILE << "\n"; return; }
    ofs << std::fixed << std::setprecision(6)
        << object.x << "," << object.y << "," << object.z << ","
        << image.x  << "," << image.y  << "\n";
    std::cout << "💾 Saved pair to " << CORR_FILE
        << " => 3D(" << object.x << ", " << object.y << ", " << object.z
        << ")  2D(" << image.x << ", " << image.y << ")\n";
}

// === 2D feature detection overlay for RIGHT viewport ===
// --- ORB tuning (more features) ---
static int   ORB_NFEATURES      = 2500;   // ↑  (try 8000–12000 if you want)
static float ORB_SCALE_FACTOR   = 1.1f;   // finer pyramid
static int   ORB_NLEVELS        = 12;     // more levels
static int   ORB_EDGE_THRESHOLD = 31;
static int   ORB_FIRST_LEVEL    = 0;
static int   ORB_WTA_K          = 2;
static auto  ORB_SCORE_TYPE     = cv::ORB::HARRIS_SCORE; // better corner quality
static int   ORB_PATCH_SIZE     = 31;
static int   ORB_FAST_THRESHOLD = 8;      // ↓ easier to trigger corners (was ~20)

cv::Ptr<cv::ORB> orb = cv::ORB::create(
    ORB_NFEATURES, ORB_SCALE_FACTOR, ORB_NLEVELS,
    ORB_EDGE_THRESHOLD, ORB_FIRST_LEVEL, ORB_WTA_K,
    ORB_SCORE_TYPE, ORB_PATCH_SIZE, ORB_FAST_THRESHOLD
);

// Contrast enhancement before ORB. 0: CLAHE on the live view only (original),
// 1: CLAHE on live view and snapshots, 2: none. Chosen with --selftest.
int g_preproc = 1;
cv::Mat PreprocessForORB(const cv::Mat& gray, bool isLiveView)
{
    const bool apply = (g_preproc == 1) || (g_preproc == 0 && isLiveView);
    if (!apply) return gray;
    static cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
    cv::Mat out;
    clahe->apply(gray, out);
    return out;
}
bool requestDetectKeypoints = false;          // set when pressing 'B'
int  maxKpToShow = ORB_NFEATURES;                       // show strongest N
std::vector<glm::vec3> kpOverlay;             // (x,y,0) in RIGHT viewport pixels
unsigned int kpVAO = 0, kpVBO = 0;            // GL buffers for overlay points

bool CaptureRightViewportToBGR(cv::Mat &outBGR);
void DetectKeypointsFromRightViewport();
void DrawKeypointOverlay(Shader& shader);

bool showKeypointsOverlay = false;

// Store all KP coords from the most recent detection (RIGHT viewport)
std::vector<cv::KeyPoint> g_lastRightKps;
std::vector<cv::Point2f>  currentKps2D;

// Saved sets of 2D points (from your 3 images)
// Each CSV row: "u,v" with u in [0, SCR_WIDTH/2), v in [0, SCR_HEIGHT)
std::vector<std::vector<cv::Point2f>> savedKpSets;
bool savedKpLoaded = false;
// === Saved 2D/3D from correspondences.csv ===
std::vector<cv::Point2f>  savedImagePointsAll; // (u,v) from CSV
std::vector<glm::vec3>  savedObjectPointsAll; // (x,y,z) from CSV (not required for K, but handy)

// Matching / overlay
int  K_MATCH_COUNT = 100;               // set 11 if you want 11
bool requestMatchK = false;            // set by K key
bool showMatchOverlay = false;

std::vector<glm::vec3> matchSavedOverlay;  // red
std::vector<glm::vec3> matchNewOverlay;    // cyan
unsigned int matchVAO1=0, matchVBO1=0;
unsigned int matchVAO2=0, matchVBO2=0;

// Optional: keep the last matched sets for downstream use (e.g., PnP)
std::vector<glm::vec3> lastMatchedObject3D;  // saved 3D for the matched saved 2D
std::vector<cv::Point2f> lastMatchedSaved2D;   // saved 2D (u,v)
std::vector<cv::Point2f> lastMatchedCurrent2D; // newly detected 2D (u,v)

bool requestAutoPnP = false;     // run auto PnP after we match
bool clearPrevPairsOnAuto = true; // optional: clear old pairs before filling new

// === Group saved correspondences into snapshots of 11 ===
struct Snapshot2D3D {
    std::vector<cv::Point2f> img; // saved (u,v) pixels
    std::vector<cv::Point3f> obj; // saved (x,y,z)
};
constexpr int SNAPSHOT_SIZE = 150;  // was 11
std::vector<Snapshot2D3D> savedSnaps;   // snapshots in file order
int lastSelectedSnapshotIdx = -1;       // which snapshot we picked last time

bool autoPairLeftFromRight = true;   // click in RIGHT auto-creates the LEFT 3D pair
bool autoSavePickedPairs   = false;  // set true if you want to append to CSV on each right pick

int counter = 0;

// === Feature bank for 9 snapshots (each ~2500 ORB features) ===
constexpr int BANK_COUNT    = 22;
constexpr int BANK_FEATURES = 2500; // target per snap
// res/snaps<map>/snap_<i>.png - filled in main() for the selected map.
std::vector<std::string> bankPaths;


struct SnapshotFeat {
    std::vector<cv::KeyPoint> kps;
    cv::Mat desc;   // CV_8U ORB descriptors
    cv::Mat gray;   // grayscale image the features were computed from
    bool   rerendered = false; // stored PNG did not match its 2D-3D pairs -> view re-rendered from the pose
    double storedDiff = -1.0;  // mean |stored - rendered| in gray levels (-1 = not checked)
};
std::vector<SnapshotFeat> featBank;      // size BANK_COUNT

// Current frame features (right view)
std::vector<cv::KeyPoint> curKps;
cv::Mat curDesc;

// For the chosen snapshot:
int selectedSnapIdx = -1;
std::vector<cv::DMatch> inlierMatchesSnapToCur; // inlier matches (snapshot->current)
cv::Mat H_snap_to_cur; // 3x3 homography


bool LoadSavedKeypointsCSV(const std::vector<std::string>& files);
void MatchTopKAndPrint();
void DrawMatchesOverlay(Shader& shader);


// ============================= Data Types =============================
struct Vertex { float x,y,z; float r,g,b; };

struct FrameSnapshot {
    glm::vec3 camPos;
    glm::vec3 camFront;
    glm::mat4 modelMatrix;
};

struct ColoredPoint { glm::vec3 pos; glm::vec3 color; };

struct Arrow {
    glm::vec3 position;  // tip position
    glm::vec3 direction; // forward (cameraFront when captured)
    glm::vec3 up;        // cameraUp when captured
};

struct CameraPose { glm::vec3 position, front, up; };


// ============================= Globals =============================

// Canvas: everything is rendered at this fixed size (left view | right view),
// matching the dataset (600x900 per view), then scaled into the window.
const unsigned int SCR_WIDTH = 1200;
const unsigned int SCR_HEIGHT = 900;
const int VIEW_W = SCR_WIDTH / 2;
const float DEFAULT_FOV = 100.0f;   // the dataset was captured with this vertical FOV
unsigned int canvasFBO = 0;         // offscreen framebuffer holding the canvas

// Camera
glm::vec3 cameraPos   = glm::vec3(300, -300, 500);
glm::vec3 cameraFront = glm::vec3(0, 0, -1);
glm::vec3 cameraUp    = glm::vec3(0, 1, 0);

float yaw   = -90.0f;
float pitch =  9.0f;
float fov   = DEFAULT_FOV;

bool  firstMouse = true;
float lastX = SCR_WIDTH / 2.0f;
float lastY = SCR_HEIGHT / 2.0f;

float deltaTime = 0.0f;
float lastFrame = 0.0f;

// Terrain
std::vector<Vertex> terrainVertices;
std::vector<unsigned int> terrainIndices;
cv::Mat heightmap;
unsigned int terrainVAO=0, terrainVBO=0, terrainEBO=0;

// Recording & playback
std::vector<FrameSnapshot> savedFrames;
int framePlaybackIndex = 0;
bool framePlaybackMode = false;

unsigned int pathVAO = 0, pathVBO = 0;
std::vector<glm::vec3> pathLineVertices;

// Picking (now GPU depth-based)
bool PickingMode = false;
std::vector<ColoredPoint> coloredPointsLeft;
std::vector<ColoredPoint> coloredPointsRight;

std::vector<glm::vec3> colorPaletteLeft = {
    {1,0,0},{0,1,0},{0,0,1},{1,1,0},{1,0,1},{0,1,1},{1,0.5f,0},{0.5f,0,1}
};
std::vector<glm::vec3> colorPaletteRight = colorPaletteLeft;
int colorIndexLeft = 0, colorIndexRight = 0;

std::vector<Arrow> arrows;               // restored arrows list
std::vector<Arrow> arrows2;               // restored arrows list
int screenshotCounter = 0;               // for right-viewport screenshots
bool mouseArrow = false;

// Pose switching
CameraPose originalPose, computedPose;
bool useComputedPose = false;
bool computed = false;

std::vector<cv::Point2f> image2DPointsRight;



// ============================= Decls =============================
void framebuffer_size_callback(GLFWwindow *window, int width, int height);
void mouse_callback(GLFWwindow *window, double xpos, double ypos);
void scroll_callback(GLFWwindow *window, double xoffset, double yoffset);
void processInput(GLFWwindow *window);
void key_callback(GLFWwindow* window, int key, int scancode, int action, int mods);
void OnKeyPress(GLFWwindow* window, int key, int mods);
void HandleCanvasClick(float x, float y);
glm::vec3 ViewRayDirection(float localX, float y, const glm::mat4& view);
void mouse_button_callback(GLFWwindow *window, int button, int action, int mods);
bool RayIntersectsTriangle(
    const glm::vec3 &orig, const glm::vec3 &dir,
    const glm::vec3 &v0, const glm::vec3 &v1, const glm::vec3 &v2,
    float &t, glm::vec3 &hitPoint);


//?://///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// ORB features for one snapshot image (same preprocessing as the live view).
void ComputeBankEntry(int i, const cv::Mat& gray)
{
    std::vector<cv::KeyPoint> kps;
    cv::Mat desc;
    const cv::Mat pre = PreprocessForORB(gray, false);
    orb->detectAndCompute(pre, cv::noArray(), kps, desc);
    if ((int)kps.size() > BANK_FEATURES) {
        cv::KeyPointsFilter::retainBest(kps, BANK_FEATURES);
        orb->compute(pre, kps, desc); // keep descriptor rows aligned with the kept keypoints
    }
    featBank[i].kps  = std::move(kps);
    featBank[i].desc = std::move(desc);
    featBank[i].gray = gray;
}

// Returns best snapshot index and fills inlierMatchesSnapToCur + H.
// Score = #inliers (higher is better).
int SelectClosestSnapshotByFeatures(bool verbose = true)
{
    if (featBank.size() != BANK_COUNT || curDesc.empty()) return -1;

    cv::BFMatcher matcher(cv::NORM_HAMMING, false);

    int bestIdx = -1; int bestInliers = -1;
    cv::Mat bestH; std::vector<cv::DMatch> bestInlierMatches;

    // Only snapshots that also have saved 2D-3D correspondences can be used for PnP.
    const int count = std::min<int>(BANK_COUNT, (int)savedSnaps.size());
    for (int i=0; i<count; ++i) {
        if (featBank[i].desc.empty()) continue;

        // KNN match snapshot -> current
        std::vector<std::vector<cv::DMatch>> knn;
        matcher.knnMatch(featBank[i].desc, curDesc, knn, 2);

        // Lowe ratio
        std::vector<cv::DMatch> good;
        good.reserve(knn.size());
        for (auto& v : knn) {
            if (v.size() < 2) continue;
            if (v[0].distance < 0.75f * v[1].distance) good.push_back(v[0]);
        }
        if (good.size() < 8) continue;

        // RANSAC homography on 2D->2D
        std::vector<cv::Point2f> src, dst;
        src.reserve(good.size()); dst.reserve(good.size());
        for (auto& m : good) {
            src.push_back(featBank[i].kps[m.queryIdx].pt); // snapshot
            dst.push_back(curKps[m.trainIdx].pt);          // current
        }

        std::vector<uchar> inlierMask;
        cv::Mat H = cv::findHomography(src, dst, cv::RANSAC, 3.0, inlierMask);
        if (H.empty()) continue;

        int inliers = 0;
        std::vector<cv::DMatch> inlierMatches; inlierMatches.reserve(good.size());
        for (size_t k=0; k<good.size(); ++k) {
            if (inlierMask[k]) { inlierMatches.push_back(good[k]); ++inliers; }
        }

        if (inliers > bestInliers) {
            bestInliers = inliers;
            bestIdx = i;
            bestH = H.clone();
            bestInlierMatches.swap(inlierMatches);
        }
    }

    selectedSnapIdx = bestIdx;
    inlierMatchesSnapToCur = std::move(bestInlierMatches);
    H_snap_to_cur = bestH;
    if (verbose && bestIdx < 0) std::cout << "No snapshot had enough consistent feature matches.\n";
    return bestIdx;
}




// Returns true and fills outLeft3D if a saved 2D is close to (u,v)
bool pickSaved3DFromSnapshot(float u, float v, glm::vec3& outLeft3D, float* outDistPx = nullptr) {
    if (lastSelectedSnapshotIdx < 0 || lastSelectedSnapshotIdx >= (int)savedSnaps.size()) return false;
    const auto& S = savedSnaps[lastSelectedSnapshotIdx];
    if (S.img.empty()) return false;

    float bestD2 = std::numeric_limits<float>::max();
    int best = -1;
    for (int i=0; i<(int)S.img.size(); ++i) {
        float dx = S.img[i].x - u, dy = S.img[i].y - v;
        float d2 = dx*dx + dy*dy;
        if (d2 < bestD2) { bestD2 = d2; best = i; }
    }
    if (best < 0) return false;
    const auto& P = S.obj[best];
    outLeft3D = glm::vec3(P.x, P.y, P.z);
    if (outDistPx) *outDistPx = std::sqrt(bestD2);
    return true;
}

bool LoadCorrespondencesCSV(const std::string& file)
{
    savedImagePointsAll.clear();
    savedObjectPointsAll.clear();
    savedSnaps.clear();

    std::ifstream ifs(file);
    if (!ifs) {
        std::cerr << "WARN: cannot open " << file << "\n";
        return false;
    }

    std::string line;
    Snapshot2D3D cur;
    int count = 0;

    while (std::getline(ifs, line)) {
        if (line.empty()) continue;

        std::stringstream ss(line);
        double x=0,y=0,z=0,u=0,v=0; char c1=0,c2=0,c3=0,c4=0;

        // Expect: x,y,z,u,v (commas). Be tolerant to whitespace.
        bool ok = false;
        if ((ss >> x >> c1 >> y >> c2 >> z >> c3 >> u >> c4 >> v) &&
            (c1==',' && c2==',' && c3==',' && c4==',')) {
            ok = true;
        } else {
            ss.clear(); ss.str(line);
            if (ss >> x >> y >> z >> u >> v) ok = true;
        }
        if (!ok) continue;

        // Flat storage (backward compatibility; optional)
        savedObjectPointsAll.emplace_back((float)x,(float)y,(float)z);
        savedImagePointsAll.emplace_back((float)u,(float)v);

        // Snapshot assembly (11 per snapshot)
        cur.obj.emplace_back((float)x,(float)y,(float)z);
        cur.img.emplace_back((float)u,(float)v);
        ++count;

        if (count == SNAPSHOT_SIZE) {
            savedSnaps.push_back(std::move(cur));
            cur = Snapshot2D3D{};
            count = 0;
        }
    }
    // If file isn’t an exact multiple of 11, keep the tail as a snapshot
    if (!cur.obj.empty()) {
        savedSnaps.push_back(std::move(cur));
    }

    std::cout << "Loaded " << savedImagePointsAll.size()
              << " 2D-3D pairs from " << file << " -> " << savedSnaps.size()
              << " snapshot group(s) of up to " << SNAPSHOT_SIZE << " pairs each\n";

    return !savedSnaps.empty();
}


bool LoadSavedKeypointsCSV(const std::vector<std::string>& files)
{
    savedKpSets.clear();
    for (const auto& f : files) {
        std::ifstream ifs(f);
        if (!ifs) { std::cerr << "WARN: cannot open " << f << "\n"; continue; }
        std::vector<cv::Point2f> pts;
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            std::stringstream ss(line);
            double u=0, v=0; char comma=0;
            if ( (ss >> u >> comma >> v) && (comma==',' || comma=='\t') ) {
                pts.emplace_back((float)u, (float)v);
            } else {
                // try space separated
                ss.clear(); ss.str(line);
                if (ss >> u >> v) pts.emplace_back((float)u, (float)v);
            }
        }
        if (!pts.empty()) {
            savedKpSets.push_back(std::move(pts));
            std::cout << "Loaded " << savedKpSets.back().size()
                      << " points from " << f << "\n";
        }
    }
    return !savedKpSets.empty();
}

// Find top-K closest pairs by 2D pixel distance (RIGHT viewport pixels)
void MatchTopKAndPrint()
{
    showMatchOverlay = false;
    matchSavedOverlay.clear();
    matchNewOverlay.clear();

    lastMatchedObject3D.clear();
    lastMatchedSaved2D.clear();
    lastMatchedCurrent2D.clear();

    if (savedSnaps.empty()) {
        std::cout << "No snapshots loaded from correspondences.csv\n";
        return;
    }
    if (currentKps2D.empty()) {
        std::cout << "No current 2D features detected.\n";
        return;
    }

    // --- Helper: score a snapshot by mean distance of top-K nearest pairs (unique saved) ---
    auto scoreSnapshot = [&](const Snapshot2D3D& S, int K, double& outMean, std::vector<int>& outSavedIdx, std::vector<int>& outCurrIdx) -> bool {
        if (S.img.empty()) return false;

        struct Pair { float d2; int curIdx; int savIdx; };
        std::vector<Pair> pairs; pairs.reserve(currentKps2D.size());

        // For each current point, find nearest saved in this snapshot
        for (int ci=0; ci<(int)currentKps2D.size(); ++ci) {
            const auto& c = currentKps2D[ci];
            float bestD2 = std::numeric_limits<float>::max();
            int bestSi = -1;
            for (int si=0; si<(int)S.img.size(); ++si) {
                const auto& s = S.img[si];
                float dx = s.x - c.x, dy = s.y - c.y;
                float d2 = dx*dx + dy*dy;
                if (d2 < bestD2) { bestD2 = d2; bestSi = si; }
            }
            if (bestSi >= 0) pairs.push_back({bestD2, ci, bestSi});
        }
        if (pairs.empty()) return false;

        std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b){ return a.d2 < b.d2; });

        // pick unique saved points, up to K
        std::vector<char> usedSaved(S.img.size(), 0);
        outSavedIdx.clear(); outCurrIdx.clear();
        outSavedIdx.reserve(K); outCurrIdx.reserve(K);

        for (const auto& p : pairs) {
            if ((int)outSavedIdx.size() >= K) break;
            if (!usedSaved[p.savIdx]) {
                usedSaved[p.savIdx] = 1;
                outSavedIdx.push_back(p.savIdx);
                outCurrIdx.push_back(p.curIdx);
            }
        }
        if (outSavedIdx.empty()) return false;

        double sum = 0.0;
        for (size_t i=0; i<outSavedIdx.size(); ++i) {
            auto& s = S.img[outSavedIdx[i]];
            auto& c = currentKps2D[outCurrIdx[i]];
            float dx = s.x - c.x, dy = s.y - c.y;
            sum += std::sqrt(dx*dx + dy*dy);
        }
        outMean = sum / outSavedIdx.size();
        return true;
    };

    // --- 1) Pick best snapshot ---
    int bestIdx = -1;
    double bestScore = 1e18;
    std::vector<int> bestSavedIdx, bestCurrIdx;

    for (int si=0; si<(int)savedSnaps.size(); ++si) {
        double score = 0.0;
        std::vector<int> tmpSaved, tmpCurr;
        if (scoreSnapshot(savedSnaps[si], K_MATCH_COUNT, score, tmpSaved, tmpCurr)) {
            if (score < bestScore) {
                bestScore = score;
                bestIdx = si;
                bestSavedIdx = std::move(tmpSaved);
                bestCurrIdx  = std::move(tmpCurr);
            }
        }
    }

    if (bestIdx < 0) {
        std::cout << "No suitable snapshot found for matching.\n";
        return;
    }
    lastSelectedSnapshotIdx = bestIdx;
    const auto& Snap = savedSnaps[bestIdx];

    std::cout << "Selected snapshot #" << bestIdx
              << " (score=" << bestScore << ", used " << bestSavedIdx.size() << " pairs)\n";

    // --- 2) Print matches (2D saved, 2D new, distance, and saved 3D) ---
    std::cout << "== Top " << bestSavedIdx.size() << " pairs from snapshot #" << bestIdx << " ==\n";
    for (size_t i=0; i<bestSavedIdx.size(); ++i) {
        int si = bestSavedIdx[i];
        int ci = bestCurrIdx[i];
        const auto& s2 = Snap.img[si];
        const auto& s3 = Snap.obj[si];
        const auto& c2 = currentKps2D[ci];
        float dx = s2.x - c2.x, dy = s2.y - c2.y;
        float d = std::sqrt(dx*dx + dy*dy);
        std::cout << i << ") SAVED 2D=(" << s2.x << "," << s2.y << ")  <->  NEW 2D=("
                  << c2.x << "," << c2.y << ")  d=" << d << " px\n"
                  << "    SAVED 3D=(" << s3.x << "," << s3.y << "," << s3.z << ")\n";
    }

    // --- 3) Fill lastMatched* for downstream auto-PnP ---
    lastMatchedObject3D.clear();
    lastMatchedSaved2D.clear();
    lastMatchedCurrent2D.clear();
    for (size_t i=0; i<bestSavedIdx.size(); ++i) {
        int si = bestSavedIdx[i];
        int ci = bestCurrIdx[i];
        const auto& s3 = Snap.obj[si];
        const auto& s2 = Snap.img[si];
        const auto& c2 = currentKps2D[ci];
        lastMatchedObject3D.emplace_back(s3.x, s3.y, s3.z); // glm::vec3
        lastMatchedSaved2D.push_back(s2);
        lastMatchedCurrent2D.push_back(c2);
    }

    // --- 4) Build overlay (saved=RED, new=CYAN) ---
    matchSavedOverlay.clear();
    matchNewOverlay.clear();
    matchSavedOverlay.reserve(bestSavedIdx.size());
    matchNewOverlay.reserve(bestSavedIdx.size());
    for (size_t i=0; i<bestSavedIdx.size(); ++i) {
        int si = bestSavedIdx[i];
        int ci = bestCurrIdx[i];
        const auto& s2 = Snap.img[si];
        const auto& c2 = currentKps2D[ci];
        matchSavedOverlay.emplace_back(s2.x, s2.y, 0.0f);
        matchNewOverlay.emplace_back(c2.x, c2.y, 0.0f);
    }

    if (!matchVAO1) { glGenVertexArrays(1, &matchVAO1); glGenBuffers(1, &matchVBO1); }
    if (!matchVAO2) { glGenVertexArrays(1, &matchVAO2); glGenBuffers(1, &matchVBO2); }

    glBindVertexArray(matchVAO1);
    glBindBuffer(GL_ARRAY_BUFFER, matchVBO1);
    glBufferData(GL_ARRAY_BUFFER, matchSavedOverlay.size()*sizeof(glm::vec3),
                 matchSavedOverlay.data(), GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(glm::vec3), (void*)0);
    glEnableVertexAttribArray(0);

    glBindVertexArray(matchVAO2);
    glBindBuffer(GL_ARRAY_BUFFER, matchVBO2);
    glBufferData(GL_ARRAY_BUFFER, matchNewOverlay.size()*sizeof(glm::vec3),
                 matchNewOverlay.data(), GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(glm::vec3), (void*)0);
    glEnableVertexAttribArray(0);

    showMatchOverlay = true;
}




void DrawMatchesOverlay(Shader& shader)
{
    if (!showMatchOverlay) return;

    // 2D ortho that maps RIGHT viewport pixels to NDC
    glm::mat4 proj2D = glm::ortho(0.0f, (float)(SCR_WIDTH/2), (float)SCR_HEIGHT, 0.0f, -1.0f, 1.0f);
    shader.use();
    shader.setMat4("projection", proj2D);
    shader.setMat4("view", glm::mat4(1.0f));
    shader.setMat4("model", glm::mat4(1.0f));
    glDisable(GL_DEPTH_TEST);

    // Saved points = RED
    if (matchVAO1 && !matchSavedOverlay.empty()) {
        shader.setBool("useUniformColor", true);
        shader.setVec3("color", glm::vec3(1.0f, 0.0f, 0.0f));
        glBindVertexArray(matchVAO1);
        glPointSize(10.0f);
        glDrawArrays(GL_POINTS, 0, (GLsizei)matchSavedOverlay.size());
    }

    // New points = CYAN
    if (matchVAO2 && !matchNewOverlay.empty()) {
        shader.setBool("useUniformColor", true);
        shader.setVec3("color", glm::vec3(0.0f, 1.0f, 1.0f));
        glBindVertexArray(matchVAO2);
        glPointSize(10.0f);
        glDrawArrays(GL_POINTS, 0, (GLsizei)matchNewOverlay.size());
    }

    glBindVertexArray(0);
    glEnable(GL_DEPTH_TEST);
}


bool CaptureRightViewportToBGR(cv::Mat &outBGR)
{
    int w = SCR_WIDTH / 2;
    int h = SCR_HEIGHT;
    std::vector<unsigned char> rgb(w * h * 3);

    // Read the right half of the offscreen canvas (always 600x900, independent of the window).
    glBindFramebuffer(GL_READ_FRAMEBUFFER, canvasFBO);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadBuffer(canvasFBO ? GL_COLOR_ATTACHMENT0 : GL_BACK);
    glReadPixels(SCR_WIDTH/2, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());

    cv::Mat img(h, w, CV_8UC3, rgb.data());
    cv::cvtColor(img, img, cv::COLOR_RGB2BGR);
    cv::flip(img, img, 0); // flip because GL origin is bottom-left

    outBGR = img.clone(); // deep copy
    return !outBGR.empty();
}

void DetectKeypointsFromRightViewport()
{
    // 1) Capture the right half of the window into a BGR image
    cv::Mat frameBGR;
    if (!CaptureRightViewportToBGR(frameBGR)) {
        std::cerr << "DetectKeypointsFromRightViewport: capture failed.\n";
        kpOverlay.clear();
        curKps.clear();
        curDesc.release();
        return;
    }

    // 2) Grayscale + (optional) CLAHE to boost local contrast
    cv::Mat gray;
    cv::cvtColor(frameBGR, gray, cv::COLOR_BGR2GRAY);
    gray = PreprocessForORB(gray, true);

    // 3) ORB detect+compute
    curKps.clear();
    curDesc.release();
    orb->detectAndCompute(gray, cv::noArray(), curKps, curDesc);

    // 4) Keep strongest BANK_FEATURES (~2500), then recompute descriptors to align rows
    if ((int)curKps.size() > BANK_FEATURES) {
        cv::KeyPointsFilter::retainBest(curKps, BANK_FEATURES);
        orb->compute(gray, curKps, curDesc);  // recompute so descriptors match retained keypoints
    }

    // 5) (Optional) simple spatial NMS to reduce clumping
    const float MIN_DIST = 4.0f; // px; tune 3–8
    if (!curKps.empty() && MIN_DIST > 0.0f) {
        std::vector<cv::KeyPoint> kept; kept.reserve(curKps.size());
        for (const auto& kp : curKps) {
            bool Far = true;
            for (const auto& q : kept) {
                float dx = kp.pt.x - q.pt.x, dy = kp.pt.y - q.pt.y;
                if (dx*dx + dy*dy < MIN_DIST*MIN_DIST) { Far = false; break; }
            }
            if (Far) kept.push_back(kp);
        }
        curKps.swap(kept);
        orb->compute(gray, curKps, curDesc);  // recompute for the NMS-filtered set
    }

    // 6) Build/update 2D overlay points (RIGHT viewport pixel coords)
    kpOverlay.clear();
    kpOverlay.reserve(curKps.size());
    for (const auto& kp : curKps) kpOverlay.emplace_back(kp.pt.x, kp.pt.y, 0.0f);

    if (kpVAO == 0) { glGenVertexArrays(1, &kpVAO); glGenBuffers(1, &kpVBO); }
    glBindVertexArray(kpVAO);
    glBindBuffer(GL_ARRAY_BUFFER, kpVBO);
    glBufferData(GL_ARRAY_BUFFER,
                 kpOverlay.size() * sizeof(glm::vec3),
                 kpOverlay.data(), GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(glm::vec3), (void*)0);
    glEnableVertexAttribArray(0);

    // 7) (Optional) if you keep a plain 2D list elsewhere, populate it here:
    // currentKps2D.clear();
    // currentKps2D.reserve(curKps.size());
    // for (const auto& kp : curKps) currentKps2D.push_back(kp.pt);
}


void DrawKeypointOverlay(Shader& shader)
{
    if (kpOverlay.empty() || kpVAO == 0) return;

    shader.use();
    // 2D ortho that maps RIGHT viewport pixels to NDC
    glm::mat4 proj2D = glm::ortho(0.0f, (float)(SCR_WIDTH/2), (float)SCR_HEIGHT, 0.0f, -1.0f, 1.0f);
    shader.setMat4("projection", proj2D);
    shader.setMat4("view", glm::mat4(1.0f));
    shader.setMat4("model", glm::mat4(1.0f));
    shader.setBool("useUniformColor", true);
    shader.setVec3("color", glm::vec3(0.0f, 1.0f, 0.0f)); // green

    glDisable(GL_DEPTH_TEST);
    glBindVertexArray(kpVAO);
    glPointSize(6.0f);
    glDrawArrays(GL_POINTS, 0, (GLsizei)kpOverlay.size());
    glBindVertexArray(0);
    glEnable(GL_DEPTH_TEST);
}


void LoadUnstructuredTerrain(const std::string &path, int sampleCount = 5000)
{
    heightmap = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (heightmap.empty())
    {
        std::cerr << "Failed to load heightmap: " << path << std::endl;
        return;
    }

    terrainVertices.clear();
    terrainIndices.clear();

    std::vector<cv::Point2f> samplePoints;
    cv::RNG rng;
    for (int i = 0; i < sampleCount; ++i)
    {
        float x = rng.uniform(0.0f, (float)heightmap.cols);
        float y = rng.uniform(0.0f, (float)heightmap.rows);
        samplePoints.emplace_back(x, y);
    }

    cv::Subdiv2D subdiv(cv::Rect(0, 0, heightmap.cols, heightmap.rows));
    for (const auto &pt : samplePoints)
        subdiv.insert(pt);

    std::vector<cv::Vec6f> triangleList;
    subdiv.getTriangleList(triangleList);

    std::map<std::pair<int, int>, int> vertexIndexMap;
    auto getIndex = [&](int x, int y) -> int
    {
        auto key = std::make_pair(x, y);
        auto it = vertexIndexMap.find(key);
        if (it != vertexIndexMap.end())
            return it->second;

        uchar gray = heightmap.at<uchar>(std::clamp(y, 0, heightmap.rows - 1), std::clamp(x, 0, heightmap.cols - 1));
        float z = (gray / 255.0f) * 80.0f;
        int idx = terrainVertices.size();
        float maxHeight = 50.0f;
        float t = std::clamp(z / maxHeight, 0.0f, 1.0f);
        float r = t;
        float g = 1.0f - fabs(t - 0.5f) * 2.0f;
        float b = 1.0f - t;
        terrainVertices.push_back({(float)x, (float)-y, z, r, g, b});
        vertexIndexMap[key] = idx;
        return idx;
    };

    for (const auto &t : triangleList)
    {
        int x1 = static_cast<int>(t[0]), y1 = static_cast<int>(t[1]);
        int x2 = static_cast<int>(t[2]), y2 = static_cast<int>(t[3]);
        int x3 = static_cast<int>(t[4]), y3 = static_cast<int>(t[5]);

        if (x1 < 0 || x1 >= heightmap.cols || y1 < 0 || y1 >= heightmap.rows)
            continue;
        if (x2 < 0 || x2 >= heightmap.cols || y2 < 0 || y2 >= heightmap.rows)
            continue;
        if (x3 < 0 || x3 >= heightmap.cols || y3 < 0 || y3 >= heightmap.rows)
            continue;

        int i1 = getIndex(x1, y1);
        int i2 = getIndex(x2, y2);
        int i3 = getIndex(x3, y3);

        terrainIndices.push_back(i1);
        terrainIndices.push_back(i2);
        terrainIndices.push_back(i3);
    }
}

// ============================= Recording / playback =============================
bool isRecording = false;
std::vector<glm::vec3> recordedPositions;
std::vector<glm::vec3> recordedFronts;

// ============================= Settings (command line) =============================
// Localization tuning. Defaults were chosen with the --selftest benchmark.
int    g_snapRadiusPx = 0;     // 0 = use homography-predicted pixels directly; >0 = snap to nearest ORB keypoint
double g_pnpReprojPx  = 4.0;   // RANSAC inlier threshold for PnP (pixels)
const int MIN_FEATURE_INLIERS = 40; // fewer consistent ORB matches = probably the wrong snapshot -> reject
bool   g_selfTest     = false;
std::string g_dumpDir;         // --dump DIR: self-test also writes the rendered view of every snapshot pose
float  g_offsetScale  = 1.0f;  // --offset-scale S: how far the self-test "moved" poses are from the snapshots
// Hidden test hooks for the interactive loop: run N frames, optionally press K, save the window.
int    g_testFrames   = 0;      // --test-frames N: quit after N frames
std::string g_testShot;          // --test-shot FILE: save the window at the end (and at "shot" steps)
// --test-script "30:B,60:K,90:T,100:P,110:click:900:450,140:C,150:shot"  (frame:action[:args])
struct TestStep { int frame = 0; std::string action; float x = 0, y = 0; };
std::vector<TestStep> g_testSteps;

// ============================= State =============================
bool cursorCaptured   = true;   // mouse-look when true, free cursor when false
bool hasComputedPose  = false;
bool pairsFromK       = false;  // the 3D-2D pair list currently holds the pairs of the last K
bool requestLocalize  = false;  // K: run localization on the next rendered frame
bool requestSaveCapture = false;// N: save the right view on the next rendered frame
double     lastDetectTime = -1.0;
glm::vec3  lastDetectPos(0.0f), lastDetectFront(0.0f);
std::vector<ColoredPoint> markersLeft; // left-view clicks (3D markers only)
float g_lineWidth = 1.0f;

struct LocalizationReport {
    bool ok = false;
    bool lowConfidence = false; // a snapshot was found but with too few consistent matches
    int snapshot = -1, featureInliers = 0, pairs = 0, pnpInliers = 0;
    double reprojErr = 0.0, ms = 0.0;
    CameraPose pose{};
};
LocalizationReport lastLoc;
double lastLocPosError = 0.0;

// ============================= Small helpers =============================
bool EnsureDir(const std::string& dir)
{
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) { std::cerr << "Cannot create folder " << dir << ": " << ec.message() << "\n"; return false; }
    return true;
}

std::string Fmt(const glm::vec3& v)
{
    std::ostringstream s;
    s << std::fixed << std::setprecision(1) << "(" << v.x << ", " << v.y << ", " << v.z << ")";
    return s.str();
}

double AngleBetweenDeg(const glm::vec3& a, const glm::vec3& b)
{
    double d = glm::dot(glm::normalize(a), glm::normalize(b));
    return glm::degrees(std::acos(std::clamp(d, -1.0, 1.0)));
}

void SetCursorCaptured(GLFWwindow* w, bool captured)
{
    cursorCaptured = captured;
    glfwSetInputMode(w, GLFW_CURSOR, captured ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
    firstMouse = true; // avoid a jump when mouse-look resumes
}

// Set the camera and keep yaw/pitch in sync so mouse-look continues smoothly.
void SetCameraPose(const glm::vec3& pos, const glm::vec3& front, const glm::vec3& up)
{
    cameraPos   = pos;
    cameraFront = glm::normalize(front);
    cameraUp    = glm::normalize(up);
    pitch = glm::degrees(std::asin(std::clamp(cameraFront.y, -1.0f, 1.0f)));
    pitch = std::clamp(pitch, -89.0f, 89.0f);
    yaw   = glm::degrees(std::atan2(cameraFront.z, cameraFront.x));
}

glm::mat4 ViewProjection()
{
    return glm::perspective(glm::radians(fov), (float)VIEW_W / (float)SCR_HEIGHT, 0.1f, 3000.0f);
}

glm::mat4 LeftModelMatrix()
{
    glm::mat4 m(1.0f);
    m = map2 ? glm::translate(m, glm::vec3(0.0f, -50.0f, -200.0f))
             : glm::translate(m, glm::vec3(0.0f, 200.0f, -300.0f));
    return glm::rotate(m, glm::radians(-65.0f), glm::vec3(1.0f, 0.0f, 0.0f));
}

glm::vec3 LeftCameraPos()
{
    return map2 ? glm::vec3(400.254f, -163.424f, 904.804f) : glm::vec3(600.254f, -0.424f, 1500.804f);
}

glm::mat4 LeftViewMatrix()
{
    const glm::vec3 g = LeftCameraPos();
    return glm::lookAt(g, g + glm::vec3(-0.107048f, 0.219846f, -0.969644f), glm::vec3(0.0f, 1.0f, 0.0f));
}

glm::mat4 RightViewMatrix()
{
    return glm::lookAt(cameraPos, cameraPos + cameraFront, cameraUp);
}

// ============================= Offscreen canvas =============================
// Everything is rendered into a fixed 1200x900 canvas (two 600x900 views): the
// resolution the dataset snapshots and correspondences were captured at. The
// canvas is then scaled into the window, so the pixel maths (ORB captures,
// picking, PnP intrinsics) is identical on any screen size or Retina factor.
GLuint canvasColorRB = 0, canvasDepthRB = 0;
struct PresentRect { int x = 0, y = 0, w = (int)SCR_WIDTH, h = (int)SCR_HEIGHT; } presentRect; // framebuffer pixels

bool CreateCanvas()
{
    glGenFramebuffers(1, &canvasFBO);
    glBindFramebuffer(GL_FRAMEBUFFER, canvasFBO);
    glGenRenderbuffers(1, &canvasColorRB);
    glBindRenderbuffer(GL_RENDERBUFFER, canvasColorRB);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, SCR_WIDTH, SCR_HEIGHT);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, canvasColorRB);
    glGenRenderbuffers(1, &canvasDepthRB);
    glBindRenderbuffer(GL_RENDERBUFFER, canvasDepthRB);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, SCR_WIDTH, SCR_HEIGHT);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, canvasDepthRB);
    const bool ok = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    return ok;
}

void PresentCanvas(GLFWwindow* window)
{
    int fbw = 0, fbh = 0;
    glfwGetFramebufferSize(window, &fbw, &fbh);
    if (fbw <= 0 || fbh <= 0) return; // minimized
    const float s = std::min(fbw / (float)SCR_WIDTH, fbh / (float)SCR_HEIGHT);
    presentRect.w = (int)std::lround(SCR_WIDTH * s);
    presentRect.h = (int)std::lround(SCR_HEIGHT * s);
    presentRect.x = (fbw - presentRect.w) / 2;
    presentRect.y = (fbh - presentRect.h) / 2;

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glViewport(0, 0, fbw, fbh);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, canvasFBO);
    glBlitFramebuffer(0, 0, SCR_WIDTH, SCR_HEIGHT,
                      presentRect.x, presentRect.y, presentRect.x + presentRect.w, presentRect.y + presentRect.h,
                      GL_COLOR_BUFFER_BIT, GL_LINEAR);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

// Window cursor position -> canvas pixel (origin top-left). False if outside the canvas.
bool CursorToCanvas(GLFWwindow* window, double cx, double cy, float& outX, float& outY)
{
    int ww = 0, wh = 0, fbw = 0, fbh = 0;
    glfwGetWindowSize(window, &ww, &wh);
    glfwGetFramebufferSize(window, &fbw, &fbh);
    if (ww <= 0 || wh <= 0 || presentRect.w <= 0 || presentRect.h <= 0) return false;
    const double fx    = cx * fbw / ww;
    const double fyTop = cy * fbh / wh;
    const double top   = fbh - (presentRect.y + presentRect.h); // canvas top edge, from window top
    outX = (float)((fx - presentRect.x) * SCR_WIDTH / presentRect.w);
    outY = (float)((fyTop - top) * SCR_HEIGHT / presentRect.h);
    return outX >= 0 && outX < SCR_WIDTH && outY >= 0 && outY < SCR_HEIGHT;
}

bool SaveCanvasPNG(const std::string& path)
{
    std::vector<unsigned char> rgb(SCR_WIDTH * SCR_HEIGHT * 3);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, canvasFBO);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, SCR_WIDTH, SCR_HEIGHT, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());
    cv::Mat img(SCR_HEIGHT, SCR_WIDTH, CV_8UC3, rgb.data()), out;
    cv::cvtColor(img, out, cv::COLOR_RGB2BGR);
    cv::flip(out, out, 0);
    return cv::imwrite(path, out);
}

bool SaveCapturePNG()
{
    const std::string dir = "res/captures";
    if (!EnsureDir(dir)) return false;
    std::string path;
    for (int i = 0; path.empty(); ++i) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "%s/capture_%03d.png", dir.c_str(), i);
        if (!fs::exists(buf)) path = buf;
    }
    cv::Mat bgr;
    if (!CaptureRightViewportToBGR(bgr) || !cv::imwrite(path, bgr)) {
        std::cerr << "[N] Could not save " << path << "\n";
        return false;
    }
    std::cout << "[N] Saved the right view to bin/" << path << "\n";
    return true;
}

// ============================= Drawing helpers =============================
GLuint immVAO = 0, immVBO = 0;

// Draw a few positions with a single colour (markers, path, camera wedges).
void DrawImmediate(Shader& shader, GLenum mode, const glm::vec3* pts, size_t n, const glm::vec3& color, float pointSize = 1.0f)
{
    if (n == 0) return;
    if (!immVAO) { glGenVertexArrays(1, &immVAO); glGenBuffers(1, &immVBO); }
    shader.use();
    shader.setBool("useUniformColor", true);
    shader.setVec3("color", color);
    glBindVertexArray(immVAO);
    glBindBuffer(GL_ARRAY_BUFFER, immVBO);
    glBufferData(GL_ARRAY_BUFFER, n * sizeof(glm::vec3), pts, GL_STREAM_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(glm::vec3), (void*)0);
    glEnableVertexAttribArray(0);
    glPointSize(pointSize);
    glDrawArrays(mode, 0, (GLsizei)n);
    glBindVertexArray(0);
}

// Camera marker for the left view: tip at the camera, widening along the view direction.
std::array<glm::vec3, 3> CameraWedge(const glm::vec3& pos, const glm::vec3& front, const glm::vec3& up)
{
    const glm::vec3 dir = -front;
    glm::vec3 right = glm::cross(dir, up);
    right = glm::length(right) < 1e-6f ? glm::vec3(1, 0, 0) : glm::normalize(right);
    const float L = 50.0f, W = 30.0f;
    return { pos, pos - dir * L + right * W, pos - dir * L - right * W };
}

void DrawTerrain(Shader& shader)
{
    shader.use();
    shader.setBool("useUniformColor", false);
    glBindVertexArray(terrainVAO);
    glDrawElements(GL_TRIANGLES, (GLsizei)terrainIndices.size(), GL_UNSIGNED_INT, 0);
    glBindVertexArray(0);
}

// Nearest intersection of a ray with the terrain mesh (mesh coordinates).
bool RaycastTerrain(const glm::vec3& orig, const glm::vec3& dir, glm::vec3& outHit, bool nearest = true)
{
    bool hit = false;
    float bestT = std::numeric_limits<float>::max();
    for (size_t i = 0; i + 2 < terrainIndices.size(); i += 3) {
        const Vertex& a = terrainVertices[terrainIndices[i + 0]];
        const Vertex& b = terrainVertices[terrainIndices[i + 1]];
        const Vertex& c = terrainVertices[terrainIndices[i + 2]];
        float t; glm::vec3 p;
        if (RayIntersectsTriangle(orig, dir, {a.x, a.y, a.z}, {b.x, b.y, b.z}, {c.x, c.y, c.z}, t, p) && t < bestT) {
            bestT = t; outHit = p; hit = true;
            if (!nearest) break; // original behaviour: first triangle in mesh order
        }
    }
    return hit;
}

// ============================= Pose estimation (PnP) =============================
// Pinhole intrinsics of the RIGHT view for the current field of view.
// glm::perspective(fovy, 600/900) => fx = fy = (H/2) / tan(fovy/2), principal point at the view centre.
cv::Mat IntrinsicsForCurrentFov()
{
    const double f = (SCR_HEIGHT / 2.0) / std::tan(glm::radians((double)fov) / 2.0);
    return (cv::Mat_<double>(3, 3) << f, 0, VIEW_W / 2.0, 0, f, SCR_HEIGHT / 2.0, 0, 0, 1);
}

// 3D terrain points + their RIGHT-view pixels -> camera pose (OpenGL convention).
bool SolvePnPPose(const std::vector<cv::Point3f>& obj, const std::vector<cv::Point2f>& img,
                  CameraPose& out, double& meanErr, int& nInliers)
{
    if (obj.size() < 4 || obj.size() != img.size()) return false;
    const cv::Mat K = IntrinsicsForCurrentFov();
    const cv::Mat dist = cv::Mat::zeros(4, 1, CV_64F);
    cv::Mat rvec, tvec;
    std::vector<int> inl;
    if (!cv::solvePnPRansac(obj, img, K, dist, rvec, tvec, false, 300, (float)g_pnpReprojPx, 0.999, inl) || inl.size() < 4)
        return false;

    // Refine on the inliers only (refining on outliers would pull the pose away).
    std::vector<cv::Point3f> o2; std::vector<cv::Point2f> i2;
    for (int k : inl) { o2.push_back(obj[k]); i2.push_back(img[k]); }
    cv::solvePnPRefineLM(o2, i2, K, dist, rvec, tvec);

    std::vector<cv::Point2f> rep;
    cv::projectPoints(o2, rvec, tvec, K, dist, rep);
    double sum = 0.0;
    for (size_t k = 0; k < i2.size(); ++k) sum += cv::norm(i2[k] - rep[k]);
    meanErr  = sum / i2.size();
    nInliers = (int)inl.size();

    // OpenCV camera: x right, y down, z forward.  Camera centre C = -R^T t.
    cv::Mat R; cv::Rodrigues(rvec, R);
    cv::Mat C = -R.t() * tvec;
    out.position = glm::vec3((float)C.at<double>(0), (float)C.at<double>(1), (float)C.at<double>(2));
    out.front = glm::normalize(glm::vec3((float)R.at<double>(2, 0), (float)R.at<double>(2, 1), (float)R.at<double>(2, 2)));
    out.up    = glm::normalize(glm::vec3((float)-R.at<double>(1, 0), (float)-R.at<double>(1, 1), (float)-R.at<double>(1, 2)));
    return true;
}

// Jump to an estimated pose, remembering the true one so T can toggle between them.
void ApplyComputedPose(const CameraPose& p)
{
    originalPose = CameraPose{cameraPos, cameraFront, cameraUp};
    computedPose = p;
    hasComputedPose = true;
    useComputedPose = true;
    if (framePlaybackMode) { framePlaybackMode = false; std::cout << "Playback stopped to show the estimated pose.\n"; }
    SetCameraPose(p.position, p.front, p.up);
    arrows2.push_back(Arrow{p.position, p.front, p.up}); // green marker in the left view
}

// C: pose from the pairs picked by hand (or the pairs used by the last K).
bool computeCameraPose()
{
    if (coloredPointsLeft.size() < 4 || coloredPointsLeft.size() != image2DPointsRight.size()) {
        std::cout << "[C] Need at least 4 picked 3D-2D pairs (press P, then click points in the RIGHT view). Have "
                  << image2DPointsRight.size() << ".\n";
        return false;
    }
    std::vector<cv::Point3f> obj; std::vector<cv::Point2f> img;
    for (size_t i = 0; i < coloredPointsLeft.size(); ++i) {
        const glm::vec3& P = coloredPointsLeft[i].pos;
        obj.emplace_back(P.x, P.y, P.z);
        img.push_back(image2DPointsRight[i]);
    }
    CameraPose p; double err = 0.0; int inl = 0;
    if (!SolvePnPPose(obj, img, p, err, inl)) { std::cout << "[C] solvePnP failed.\n"; return false; }
    const CameraPose truth{cameraPos, cameraFront, cameraUp};
    ApplyComputedPose(p);
    std::cout << std::fixed << std::setprecision(2)
              << "[C] Pose from " << obj.size() << (pairsFromK ? " pairs of the last K (" : " picked pairs (") << inl << " inliers, mean reprojection error " << err << " px)\n"
              << "    estimated position " << Fmt(p.position) << ", current position " << Fmt(truth.position)
              << ", difference " << glm::distance(p.position, truth.position) << " units\n";
    std::cout.unsetf(std::ios::floatfield); std::cout.precision(6);
    return true;
}

// K: localize the RIGHT view against the snapshot feature bank.
//   1) ORB features of the current view
//   2) closest snapshot = most RANSAC-homography inliers (descriptor matching)
//   3) map that snapshot's saved 2D points into the current view with the homography
//   4) saved 3D points + mapped 2D points -> solvePnPRansac -> camera pose
bool LocalizeCurrentView(LocalizationReport& rep, bool verbose)
{
    const auto t0 = std::chrono::steady_clock::now();
    rep = LocalizationReport{};
    if (featBank.size() != (size_t)BANK_COUNT || featBank[0].desc.empty() || savedSnaps.empty()) {
        if (verbose) std::cout << "[K] The feature bank / correspondences are not loaded, so localization is unavailable.\n";
        return false;
    }
    DetectKeypointsFromRightViewport();
    if (curDesc.empty()) { if (verbose) std::cout << "[K] No features found in the current view.\n"; return false; }

    const int idx = SelectClosestSnapshotByFeatures(verbose);
    if (idx < 0 || idx >= (int)savedSnaps.size()) {
        if (verbose) std::cout << "[K] No snapshot matches the current view well enough. Move closer to an area covered by the dataset.\n";
        return false;
    }
    rep.snapshot = idx;
    rep.featureInliers = (int)inlierMatchesSnapToCur.size();
    if (rep.featureInliers < MIN_FEATURE_INLIERS) {
        rep.lowConfidence = true;
        if (verbose) std::cout << "[K] Low confidence: best snapshot #" << idx << " has only " << rep.featureInliers
                               << " consistent feature matches (need " << MIN_FEATURE_INLIERS << ").\n"
                               << "    The camera was not moved. Fly closer to an area covered by the dataset snapshots and try again.\n";
        return false;
    }

    // Saved 2D points are continuous window coordinates (pixel centre at +0.5);
    // ORB keypoints/homography use pixel-centre coordinates, so convert around H.
    const Snapshot2D3D& S = savedSnaps[idx];
    std::vector<cv::Point2f> src, pred;
    for (const auto& p : S.img) src.emplace_back(p.x - 0.5f, p.y - 0.5f);
    cv::perspectiveTransform(src, pred, H_snap_to_cur);

    std::vector<cv::Point3f> obj; std::vector<cv::Point2f> img;
    for (size_t i = 0; i < pred.size(); ++i) {
        cv::Point2f p = pred[i];
        if (g_snapRadiusPx > 0) {
            int best = -1; float bestD2 = (float)(g_snapRadiusPx * g_snapRadiusPx);
            for (int j = 0; j < (int)curKps.size(); ++j) {
                const float dx = curKps[j].pt.x - p.x, dy = curKps[j].pt.y - p.y;
                const float d2 = dx * dx + dy * dy;
                if (d2 < bestD2) { bestD2 = d2; best = j; }
            }
            if (best < 0) continue;
            p = curKps[best].pt;
        }
        p += cv::Point2f(0.5f, 0.5f);
        if (p.x < 0 || p.x >= VIEW_W || p.y < 0 || p.y >= SCR_HEIGHT) continue; // not visible in this view
        obj.push_back(S.obj[i]);
        img.push_back(p);
    }
    rep.pairs = (int)obj.size();
    if (obj.size() < 6) {
        if (verbose) std::cout << "[K] Only " << obj.size() << " usable 2D-3D pairs (need 6).\n";
        return false;
    }
    if (!SolvePnPPose(obj, img, rep.pose, rep.reprojErr, rep.pnpInliers)) {
        if (verbose) std::cout << "[K] solvePnP failed.\n";
        return false;
    }

    // Keep the pairs (as the original code did): coloured dots in the left view, reusable by C.
    coloredPointsLeft.clear(); image2DPointsRight.clear(); colorIndexLeft = 0;
    for (size_t i = 0; i < obj.size(); ++i) {
        const glm::vec3 col = colorPaletteLeft[colorIndexLeft++ % colorPaletteLeft.size()];
        coloredPointsLeft.push_back({glm::vec3(obj[i].x, obj[i].y, obj[i].z), col});
        image2DPointsRight.push_back(img[i]);
    }
    pairsFromK = true;
    rep.ok = true;
    rep.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

void PrintLocalizationReport(const LocalizationReport& r, const CameraPose& truth)
{
    const double pe = glm::distance(r.pose.position, truth.position);
    const double ae = AngleBetweenDeg(r.pose.front, truth.front);
    std::cout << std::fixed << std::setprecision(2)
              << "[K] Localized in " << r.ms << " ms\n"
              << "    closest snapshot ...... #" << r.snapshot << "  (" << r.featureInliers << " ORB feature inliers)\n"
              << "    2D-3D pairs ........... " << r.pairs << "  (PnP inliers " << r.pnpInliers
              << ", mean reprojection error " << r.reprojErr << " px)\n"
              << "    estimated position .... " << Fmt(r.pose.position) << "\n"
              << "    true position ......... " << Fmt(truth.position) << "\n"
              << "    error ................. " << pe << " units, view direction off by " << ae << " deg\n"
              << "    The camera now shows the estimated pose (green marker on the left). Press T to toggle back.\n";
    std::cout.unsetf(std::ios::floatfield); std::cout.precision(6);
}

void AddRecordedFrame()
{
    arrows.push_back(Arrow{cameraPos, cameraFront, cameraUp});
    FrameSnapshot s;
    s.camPos = cameraPos;
    s.camFront = cameraFront;
    s.modelMatrix = LeftModelMatrix();
    savedFrames.push_back(s);
    std::cout << "[REC] Saved frame " << savedFrames.size() << " (blue marker in the left view)\n";
}

// Work that needs the freshly rendered RIGHT view (called before overlays are drawn).
void HandleCaptureRequests()
{
    if (requestLocalize) {
        requestLocalize = false;
        LocalizationReport rep;
        const CameraPose truth{cameraPos, cameraFront, cameraUp};
        if (LocalizeCurrentView(rep, true)) {
            ApplyComputedPose(rep.pose);
            PrintLocalizationReport(rep, truth);
            lastLoc = rep;
            lastLocPosError = glm::distance(rep.pose.position, truth.position);
        }
    }
    if (requestSaveCapture) {
        requestSaveCapture = false;
        SaveCapturePNG();
    }
    if (showKeypointsOverlay) {
        const bool moved = glm::distance(cameraPos, lastDetectPos) > 0.01f || glm::distance(cameraFront, lastDetectFront) > 1e-4f;
        if (requestDetectKeypoints || (moved && glfwGetTime() - lastDetectTime > 0.25)) {
            DetectKeypointsFromRightViewport();
            requestDetectKeypoints = false;
            lastDetectTime = glfwGetTime(); lastDetectPos = cameraPos; lastDetectFront = cameraFront;
        }
    }
}

// Render both views into the canvas.
void RenderFrame(Shader& shader, bool handleRequests = true)
{
    glBindFramebuffer(GL_FRAMEBUFFER, canvasFBO);
    glViewport(0, 0, SCR_WIDTH, SCR_HEIGHT);
    glEnable(GL_DEPTH_TEST);
    glClearColor(0.2f, 0.3f, 0.3f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    if (framePlaybackMode && !savedFrames.empty()) {
        const FrameSnapshot& f = savedFrames[framePlaybackIndex];
        cameraPos = f.camPos;
        cameraFront = f.camFront;
    }
    const glm::mat4 projection = ViewProjection();
    const glm::vec3 white(1.0f), blue(0.0f, 0.0f, 1.0f), green(0.0f, 1.0f, 0.0f);

    // ---- LEFT: fixed global view of the terrain, showing where the camera is ----
    glViewport(0, 0, VIEW_W, SCR_HEIGHT);
    shader.use();
    shader.setMat4("projection", projection);
    shader.setMat4("view", LeftViewMatrix());
    shader.setMat4("model", LeftModelMatrix());
    DrawTerrain(shader);

    if (!recordedPositions.empty() && !framePlaybackMode) {
        glLineWidth(g_lineWidth);
        DrawImmediate(shader, GL_LINE_STRIP, recordedPositions.data(), recordedPositions.size(), white);
        glLineWidth(1.0f);
    }
    auto wedge = CameraWedge(cameraPos, cameraFront, cameraUp);
    DrawImmediate(shader, GL_TRIANGLES, wedge.data(), 3, white);
    glDepthFunc(GL_LEQUAL); // markers at the camera's own pose stay visible
    for (const auto& a : arrows)  { auto w = CameraWedge(a.position, a.direction, a.up); DrawImmediate(shader, GL_TRIANGLES, w.data(), 3, blue); }
    for (const auto& a : arrows2) { auto w = CameraWedge(a.position, a.direction, a.up); DrawImmediate(shader, GL_TRIANGLES, w.data(), 3, green); }
    const float leftPtSize = coloredPointsLeft.size() > 20 ? 8.0f : 20.0f;
    for (const auto& pt : coloredPointsLeft) DrawImmediate(shader, GL_POINTS, &pt.pos, 1, pt.color, leftPtSize);
    for (const auto& pt : markersLeft)       DrawImmediate(shader, GL_POINTS, &pt.pos, 1, pt.color, 20.0f);
    glDepthFunc(GL_LESS);

    // ---- RIGHT: what the camera sees ----
    glViewport(VIEW_W, 0, VIEW_W, SCR_HEIGHT);
    shader.use();
    shader.setMat4("projection", projection);
    shader.setMat4("view", RightViewMatrix());
    shader.setMat4("model", glm::mat4(1.0f));
    DrawTerrain(shader);

    if (handleRequests) HandleCaptureRequests(); // reads the clean right view (no overlays yet)

    // ---- RIGHT overlays (not part of any capture) ----
    glDisable(GL_DEPTH_TEST);
    for (const auto& pt : coloredPointsRight) DrawImmediate(shader, GL_POINTS, &pt.pos, 1, pt.color, 20.0f);
    glEnable(GL_DEPTH_TEST);
    if (showKeypointsOverlay) DrawKeypointOverlay(shader);
    DrawMatchesOverlay(shader);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void UpdateWindowTitle(GLFWwindow* w)
{
    std::ostringstream t;
    t << "Terrain Viewer - map " << (map1 ? 1 : 2) << " - FOV " << (int)std::lround(fov);
    t << (cursorCaptured ? " - mouse-look (Tab frees cursor)" : " - cursor free (Tab for mouse-look)");
    if (PickingMode) t << " - PICKING";
    if (isRecording) t << " - REC";
    if (framePlaybackMode) t << " - playback " << framePlaybackIndex + 1 << "/" << savedFrames.size();
    if (showKeypointsOverlay) t << " - " << kpOverlay.size() << " features";
    if (lastLoc.ok) t << " - last K: snapshot #" << lastLoc.snapshot << ", error " << std::fixed << std::setprecision(1) << lastLocPosError;
    t << " - H: help";
    static std::string last;
    if (t.str() != last) { last = t.str(); glfwSetWindowTitle(w, last.c_str()); }
}

void PrintHelp()
{
    std::cout <<
        "\n================================ CONTROLS ================================\n"
        "  Mouse ........... look around (while the cursor is captured)\n"
        "  W A S D ......... move the camera\n"
        "  Scroll .......... zoom (field of view 20-120 deg)    F ... reset to 100 deg\n"
        "  Tab ............. capture / release the mouse cursor\n"
        "  K ............... LOCALIZE: estimate the camera pose from the right view\n"
        "                    (ORB feature matching + homography + PnP)\n"
        "  T ............... toggle between the true pose and the last estimated pose\n"
        "  B ............... show / hide ORB feature points (green) on the right view\n"
        "  N ............... save the right view as a PNG (bin/res/captures/)\n"
        "  R ............... start / stop recording the camera path (white line, left view)\n"
        "  Shift+R ......... start / stop playback of frames saved with K or B while recording\n"
        "  Left / Right .... previous / next frame during playback\n"
        "  P ............... picking mode: click the RIGHT view to add a 3D-2D pair\n"
        "                    (saved to the correspondences CSV); left-view clicks add markers\n"
        "  C ............... estimate the pose from the picked pairs (needs >= 4)\n"
        "  X ............... print the camera position     H ... print this help\n"
        "  Esc ............. quit\n"
        "==========================================================================\n\n";
}

void PrintUsage()
{
    std::cout <<
        "Usage: ./main [--map 1|2] [--selftest]\n"
        "  --map N       terrain / dataset to load (default 2)\n"
        "  --selftest    render known camera poses, localize each one and report the accuracy\n"
        "Advanced: --snap PX (snap to keypoints within PX, 0=off), --pnp-px PX (RANSAC threshold),\n"
        "          --preproc N (0: CLAHE live only, 1: CLAHE live+bank, 2: none)\n";
}

void ChdirToExecutableDir(const char* argv0)
{
    std::error_code ec;
    const fs::path dir = fs::absolute(fs::path(argv0), ec).parent_path();
    if (!ec && !dir.empty() && fs::exists(dir / "res", ec)) fs::current_path(dir, ec);
}

// Save what the window currently shows (the default framebuffer after PresentCanvas).
void SaveWindowShot(GLFWwindow* window, const std::string& base, int frame)
{
    if (base.empty()) return;
    std::string path = base;
    if (frame >= 0) {
        const size_t dot = base.rfind('.');
        path = base.substr(0, dot) + "_" + std::to_string(frame) + (dot == std::string::npos ? ".png" : base.substr(dot));
    }
    int fbw = 0, fbh = 0;
    glfwGetFramebufferSize(window, &fbw, &fbh);
    std::vector<unsigned char> px((size_t)fbw * fbh * 3);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glReadBuffer(GL_BACK);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, fbw, fbh, GL_RGB, GL_UNSIGNED_BYTE, px.data());
    cv::Mat img(fbh, fbw, CV_8UC3, px.data()), out;
    cv::cvtColor(img, out, cv::COLOR_RGB2BGR);
    cv::flip(out, out, 0);
    cv::imwrite(path, out);
    int ww = 0, wh = 0;
    glfwGetWindowSize(window, &ww, &wh);
    std::cout << "[test] saved " << path << " (window " << ww << "x" << wh << " pt, framebuffer " << fbw << "x" << fbh
              << " px, canvas shown at " << presentRect.w << "x" << presentRect.h << " px)\n";
}

// ============================= Feature bank =============================
// Every snapshot image must show exactly the view its 150 saved 2D-3D pairs were
// clicked in, otherwise the homography maps the 2D points to the wrong places.
// The pairs pin down that camera pose (PnP fits them with ~0 px error), so we
// render the pose and compare. If the stored PNG does not match (e.g. it was
// overwritten later by a screenshot from a slightly different place), the
// features are taken from the rendered view instead. Files on disk are untouched.
const double BANK_MATCH_MAX_DIFF = 3.0; // gray levels; consistent snapshots differ by < 1

bool BuildFeatureBank(Shader& shader)
{
    featBank.clear();
    featBank.resize(BANK_COUNT);
    const glm::vec3 savedPos = cameraPos, savedFront = cameraFront, savedUp = cameraUp;
    const float savedFov = fov;
    fov = DEFAULT_FOV;

    int rerendered = 0, missingPose = 0;
    size_t total = 0;
    for (int i = 0; i < BANK_COUNT; ++i) {
        cv::Mat stored = (i < (int)bankPaths.size()) ? cv::imread(bankPaths[i], cv::IMREAD_GRAYSCALE) : cv::Mat();
        cv::Mat chosen = stored;

        CameraPose pose; double err = 0.0; int inl = 0;
        if (i < (int)savedSnaps.size() && SolvePnPPose(savedSnaps[i].obj, savedSnaps[i].img, pose, err, inl)) {
            SetCameraPose(pose.position, pose.front, pose.up);
            RenderFrame(shader, false);
            cv::Mat bgr, rendered;
            CaptureRightViewportToBGR(bgr);
            cv::cvtColor(bgr, rendered, cv::COLOR_BGR2GRAY);
            if (!stored.empty() && stored.size() == rendered.size()) {
                cv::Mat d; cv::absdiff(stored, rendered, d);
                featBank[i].storedDiff = cv::mean(d)[0];
            }
            if (stored.empty() || featBank[i].storedDiff < 0 || featBank[i].storedDiff > BANK_MATCH_MAX_DIFF) {
                chosen = rendered;
                featBank[i].rerendered = true;
                ++rerendered;
            }
        } else {
            ++missingPose;
        }
        if (chosen.empty()) {
            std::cerr << "Snapshot " << i << ": no image (" << (i < (int)bankPaths.size() ? bankPaths[i] : "?")
                      << ") and no 2D-3D pairs to rebuild it from.\n";
            featBank.clear();
            SetCameraPose(savedPos, savedFront, savedUp); fov = savedFov;
            return false;
        }
        ComputeBankEntry(i, chosen);
        total += featBank[i].kps.size();
    }
    SetCameraPose(savedPos, savedFront, savedUp);
    fov = savedFov;

    std::cout << "Feature bank: " << BANK_COUNT << " snapshots, ~" << total / BANK_COUNT << " ORB features each\n";
    if (rerendered > 0) {
        std::cout << "  NOTE: " << rerendered << " of " << BANK_COUNT << " stored snapshot images do not match their saved 2D-3D pairs";
        std::cout << " (snapshots";
        for (int i = 0; i < BANK_COUNT; ++i) if (featBank[i].rerendered) std::cout << " " << i;
        std::cout << ").\n        Their views were re-rendered from the camera poses in " << CORR_FILE << " so localization stays correct.\n";
    } else {
        std::cout << "  All stored snapshot images match their saved 2D-3D pairs.\n";
    }
    if (missingPose > 0)
        std::cout << "  " << missingPose << " snapshot(s) have no 2D-3D pairs and cannot be used for localization.\n";
    return true;
}

// ============================= Self-test =============================
// For every snapshot: the dataset's 2D-3D pairs give the exact camera pose it was
// taken from. Render that pose ("exact") and a shifted/rotated pose ("moved"),
// run the same localization as the K key, and compare with the known pose.
int RunSelfTest(Shader& shader)
{
    std::cout << "\n=== SELF-TEST: map " << (map1 ? 1 : 2) << " ===\n";
    if (savedSnaps.empty() || featBank.size() != (size_t)BANK_COUNT || featBank[0].desc.empty()) {
        std::cout << "Dataset not loaded - cannot run the self-test.\n";
        return 1;
    }
    fov = DEFAULT_FOV;
    struct Case { const char* kind; int snap; CameraPose pose; };
    std::vector<Case> cases;
    // The viewer's start-up pose (what you get if you press K right after launch).
    cases.push_back({"start", -1, CameraPose{cameraPos, cameraFront, cameraUp}});
    for (int i = 0; i < std::min<int>(BANK_COUNT, (int)savedSnaps.size()); ++i) {
        CameraPose gt; double err = 0.0; int inl = 0;
        if (!SolvePnPPose(savedSnaps[i].obj, savedSnaps[i].img, gt, err, inl)) { std::cout << "snapshot " << i << ": no ground-truth pose\n"; continue; }
        cases.push_back({"exact", i, gt});
        CameraPose m = gt;
        const glm::vec3 right = glm::normalize(glm::cross(gt.front, gt.up));
        m.position += (right * 20.0f + gt.front * 15.0f) * g_offsetScale;
        m.front = glm::normalize(glm::vec3(glm::rotate(glm::mat4(1.0f), glm::radians(4.0f * g_offsetScale), gt.up) * glm::vec4(gt.front, 0.0f)));
        cases.push_back({"moved", i, m});
    }

    const double MAX_POS_ERR = 10.0, MAX_ANG_ERR = 2.0;
    std::cout << "\"exact\" = the pose a snapshot was taken from, \"moved\" = that pose shifted "
              << 25.0f * g_offsetScale << " units and turned " << 4.0f * g_offsetScale << " deg,\n"
              << "\"start\" = the viewer's start-up pose. bank = stored image or re-rendered view.\n\n";
    std::cout << "case          bank     found  feat.inl  pairs  pnp.inl  reproj(px)  pos.err  ang.err(deg)  render.diff   ms   result\n";
    int passed = 0, rejected = 0;
    std::vector<double> posErrs, angErrs, diffs;
    for (size_t c = 0; c < cases.size(); ++c) {
        const Case& tc = cases[c];
        SetCameraPose(tc.pose.position, tc.pose.front, tc.pose.up);
        RenderFrame(shader, false);
        if (c == 0) SaveCanvasPNG("selftest_canvas.png");
        if (!g_dumpDir.empty() && std::string(tc.kind) == "exact") {
            cv::Mat bgr; CaptureRightViewportToBGR(bgr);
            char name[64]; std::snprintf(name, sizeof name, "/group_%02d.png", tc.snap);
            EnsureDir(g_dumpDir); cv::imwrite(g_dumpDir + name, bgr);
        }

        double diff = -1.0;
        if (std::string(tc.kind) == "exact") { // how close is this render to the stored snapshot image?
            cv::Mat bgr, gray, d;
            CaptureRightViewportToBGR(bgr);
            cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
            cv::absdiff(gray, featBank[tc.snap].gray, d);
            diff = cv::mean(d)[0];
            diffs.push_back(diff);
        }
        LocalizationReport rep;
        const bool ok = LocalizeCurrentView(rep, false);
        const double pe = ok ? glm::distance(rep.pose.position, tc.pose.position) : -1.0;
        const double ae = ok ? AngleBetweenDeg(rep.pose.front, tc.pose.front) : -1.0;
        const bool pass = ok && pe < MAX_POS_ERR && ae < MAX_ANG_ERR;
        rejected += rep.lowConfidence;
        if (ok) { posErrs.push_back(pe); angErrs.push_back(ae); }
        passed += pass;

        char line[256], name[32];
        if (tc.snap < 0) std::snprintf(name, sizeof name, "%-12s", tc.kind);
        else             std::snprintf(name, sizeof name, "snap%02d %-5s", tc.snap, tc.kind);
        const char* bank = tc.snap < 0 ? "-" : (featBank[tc.snap].rerendered ? "rerender" : "stored");
        std::snprintf(line, sizeof line, "%s  %-8s %5d  %8d  %5d  %7d  %10.2f  %7.2f  %12.2f  %11s  %4.0f   %s\n",
                      name, bank, rep.snapshot, rep.featureInliers, rep.pairs, rep.pnpInliers, rep.reprojErr,
                      pe, ae, diff < 0 ? "-" : std::to_string(diff).substr(0, 5).c_str(), rep.ms,
                      pass ? "PASS" : (rep.lowConfidence ? "REJECTED (low confidence)" : "FAIL"));
        std::cout << line;
    }
    auto median = [](std::vector<double> v) { if (v.empty()) return -1.0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    auto maxOf  = [](const std::vector<double>& v) { return v.empty() ? -1.0 : *std::max_element(v.begin(), v.end()); };
    std::cout << std::fixed << std::setprecision(2)
              << "\nPassed " << passed << " / " << cases.size() << "  (pass = position error < " << MAX_POS_ERR
              << " units and view direction error < " << MAX_ANG_ERR << " deg)\n"
              << "Rejected as low confidence (camera not moved): " << rejected << "\n"
              << "Position error: median " << median(posErrs) << ", max " << maxOf(posErrs) << " units"
              << "   (camera height above the terrain is ~150-300 units)\n"
              << "Direction error: median " << median(angErrs) << ", max " << maxOf(angErrs) << " deg\n"
              << "Render vs stored snapshot: median mean-abs-difference " << median(diffs) << " gray levels (0-255)\n"
              << "Saved a picture of the first test view to bin/selftest_canvas.png\n";

    // Picking check: cast a ray through every 3rd saved pixel from its snapshot pose and
    // compare with the saved 3D point. The dataset was made with the original picking,
    // which kept the FIRST triangle hit in mesh order, not the nearest (visible) one.
    int rows = 0, nearestSame = 0, firstSame = 0, hidden = 0;
    for (int i = 0; i < std::min<int>(BANK_COUNT, (int)savedSnaps.size()); ++i) {
        CameraPose gt; double err = 0.0; int inl = 0;
        if (!SolvePnPPose(savedSnaps[i].obj, savedSnaps[i].img, gt, err, inl)) continue;
        SetCameraPose(gt.position, gt.front, gt.up);
        for (size_t r = 0; r < savedSnaps[i].img.size(); r += 3) {
            const cv::Point2f& uv = savedSnaps[i].img[r];
            const glm::vec3 saved(savedSnaps[i].obj[r].x, savedSnaps[i].obj[r].y, savedSnaps[i].obj[r].z);
            const glm::vec3 dir = ViewRayDirection(uv.x, uv.y, RightViewMatrix());
            glm::vec3 hn, hf;
            const bool okN = RaycastTerrain(cameraPos, dir, hn, true);
            const bool okF = RaycastTerrain(cameraPos, dir, hf, false);
            ++rows;
            if (okN && glm::distance(hn, saved) < 0.5f) ++nearestSame;
            if (okF && glm::distance(hf, saved) < 0.5f) ++firstSame;
            if (okN && okF && glm::distance(hn, hf) > 0.5f) ++hidden;
        }
    }
    std::cout << "Picking check (" << rows << " saved pixels): original first-hit picking reproduces "
              << 100.0 * firstSame / std::max(rows, 1) << "% of the saved 3D points, nearest-hit picking "
              << 100.0 * nearestSame / std::max(rows, 1) << "%.\n"
              << "  " << hidden << " saved points (" << 100.0 * hidden / std::max(rows, 1)
              << "%) lie on terrain hidden behind a nearer hill - the outliers the fixed picking no longer creates.\n";
    std::cout.unsetf(std::ios::floatfield); std::cout.precision(6);
    return passed * 10 >= (int)cases.size() * 9 ? 0 : 1; // >= 90% must pass
}

// ============================= main =============================
int main(int argc, char** argv)
{
    std::cout << std::unitbuf; // flush every line (logs survive Ctrl+C / redirects)

    // ---- command line ----
    int mapId = 2;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--map" || a == "-m") && i + 1 < argc) mapId = std::atoi(argv[++i]);
        else if (a == "--selftest")                     g_selfTest = true;
        else if (a == "--snap" && i + 1 < argc)          g_snapRadiusPx = std::atoi(argv[++i]);
        else if (a == "--pnp-px" && i + 1 < argc)        g_pnpReprojPx = std::atof(argv[++i]);
        else if (a == "--preproc" && i + 1 < argc)       g_preproc = std::atoi(argv[++i]);
        else if (a == "--dump" && i + 1 < argc)          g_dumpDir = argv[++i];
        else if (a == "--offset-scale" && i + 1 < argc)  g_offsetScale = (float)std::atof(argv[++i]);
        else if (a == "--test-frames" && i + 1 < argc)   g_testFrames = std::atoi(argv[++i]);
        else if (a == "--test-script" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                std::stringstream ts(tok);
                std::string f, act, xs, ys;
                std::getline(ts, f, ':'); std::getline(ts, act, ':'); std::getline(ts, xs, ':'); std::getline(ts, ys, ':');
                TestStep st; st.frame = std::atoi(f.c_str()); st.action = act;
                st.x = (float)std::atof(xs.c_str()); st.y = (float)std::atof(ys.c_str());
                g_testSteps.push_back(st);
            }
            g_readOnlyData = true;
        }
        else if (a == "--test-shot" && i + 1 < argc)     g_testShot = argv[++i];
        else if (a == "--help" || a == "-h")             { PrintUsage(); return 0; }
        else { std::cerr << "Unknown option: " << a << "\n"; PrintUsage(); return 2; }
    }
    if (mapId != 1 && mapId != 2) { std::cerr << "--map must be 1 or 2\n"; return 2; }
    map1 = (mapId == 1);
    map2 = !map1;
    CORR_FILE = map1 ? "correspondences1.csv" : "correspondences2.csv";
    bankPaths.clear();
    for (int i = 0; i < BANK_COUNT; ++i)
        bankPaths.push_back("res/snaps" + std::to_string(mapId) + "/snap_" + std::to_string(i) + ".png");

    // Run from the folder that holds the binary, wherever it was launched from.
    ChdirToExecutableDir(argv[0]);
    std::error_code ec;
    std::cout << "Working directory: " << fs::current_path(ec).string() << "\n";

    // ---- required files ----
    const std::string vsPath = "../src/7.3.camera.vs", fsPath = "../src/7.3.camera.fs";
    const std::string heightmapPath = map1 ? "res/heightmap1.png" : "res/heightmap2.png";
    bool missing = false;
    for (const std::string& p : {vsPath, fsPath, heightmapPath})
        if (!fs::exists(p)) { std::cerr << "ERROR: missing " << p << "\n"; missing = true; }
    if (missing) {
        std::cerr << "Build with `make` in the project folder, then run bin/main (or simply `make run`).\n";
        return 1;
    }

    // ---- window + OpenGL ----
    if (!glfwInit()) { std::cerr << "Failed to initialise GLFW\n"; return 1; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE); // required for 3.3 core on macOS
#endif
    glfwWindowHint(GLFW_RESIZABLE, GL_TRUE);
    if (g_selfTest) glfwWindowHint(GLFW_VISIBLE, GL_FALSE);

    // Fit the window on the screen (the canvas is scaled, so any size works).
    int winW = SCR_WIDTH, winH = SCR_HEIGHT, mx = 0, my = 0, mw = 0, mh = 0;
    if (GLFWmonitor* mon = glfwGetPrimaryMonitor()) {
#if GLFW_VERSION_MAJOR > 3 || (GLFW_VERSION_MAJOR == 3 && GLFW_VERSION_MINOR >= 3)
        glfwGetMonitorWorkarea(mon, &mx, &my, &mw, &mh);
#else   // older GLFW headers (e.g. includes/ on Windows): use the whole screen
        if (const GLFWvidmode* vm = glfwGetVideoMode(mon)) { mw = vm->width; mh = vm->height - 40; my = 40; }
#endif
        if (mw > 0 && mh > 0) {
            const float s = std::min({1.0f, (mw - 40) / (float)SCR_WIDTH, (mh - 60) / (float)SCR_HEIGHT});
            winW = (int)(SCR_WIDTH * s);
            winH = (int)(SCR_HEIGHT * s);
        }
    }
    GLFWwindow* window = glfwCreateWindow(winW, winH, "Terrain Viewer", NULL, NULL);
    if (window == NULL) {
        std::cerr << "Failed to create GLFW window\n";
        glfwTerminate();
        return 1;
    }
    if (mw > 0) glfwSetWindowPos(window, mx + (mw - winW) / 2, my + std::max(30, (mh - winH) / 2));
#if GLFW_VERSION_MAJOR > 3 || (GLFW_VERSION_MAJOR == 3 && GLFW_VERSION_MINOR >= 2)
    glfwSetWindowAspectRatio(window, SCR_WIDTH, SCR_HEIGHT);
#endif
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);
    glfwSetCursorPosCallback(window, mouse_callback);
    glfwSetScrollCallback(window, scroll_callback);
    glfwSetMouseButtonCallback(window, mouse_button_callback);
    glfwSetKeyCallback(window, key_callback);

    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cerr << "Failed to initialise GLAD\n";
        return 1;
    }
    if (!CreateCanvas()) {
        std::cerr << "Failed to create the offscreen canvas\n";
        return 1;
    }
#ifndef __APPLE__ // forward-compatible macOS contexts only allow 1-pixel lines
    GLfloat lw[2] = {1.0f, 1.0f};
    glGetFloatv(GL_ALIASED_LINE_WIDTH_RANGE, lw);
    g_lineWidth = std::min(3.0f, lw[1]);
#endif
    glEnable(GL_DEPTH_TEST);

    Shader shader(vsPath.c_str(), fsPath.c_str());

    LoadUnstructuredTerrain(heightmapPath, 5000);
    if (terrainIndices.empty()) { std::cerr << "Terrain mesh is empty\n"; return 1; }

    glGenVertexArrays(1, &terrainVAO);
    glGenBuffers(1, &terrainVBO);
    glGenBuffers(1, &terrainEBO);
    glBindVertexArray(terrainVAO);
    glBindBuffer(GL_ARRAY_BUFFER, terrainVBO);
    glBufferData(GL_ARRAY_BUFFER, terrainVertices.size() * sizeof(Vertex), terrainVertices.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, terrainEBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, terrainIndices.size() * sizeof(unsigned int), terrainIndices.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glBindVertexArray(0);
    std::cout << "Terrain: " << terrainVertices.size() << " vertices, " << terrainIndices.size() / 3 << " triangles\n";

    // Start looking where the original yaw/pitch point (instead of snapping on the first mouse move).
    SetCameraPose(cameraPos,
                  glm::vec3(std::cos(glm::radians(yaw)) * std::cos(glm::radians(pitch)), std::sin(glm::radians(pitch)),
                            std::sin(glm::radians(yaw)) * std::cos(glm::radians(pitch))),
                  cameraUp);

    // ---- dataset: 2D-3D correspondences + snapshot feature bank ----
    std::cout << "Loading dataset for map " << mapId << "...\n";
    if (!LoadCorrespondencesCSV(CORR_FILE)) std::cout << "WARNING: " << CORR_FILE << " not loaded - localization (K) is unavailable.\n";
    if (!BuildFeatureBank(shader)) std::cout << "WARNING: snapshot feature bank not built - localization (K) is unavailable.\n";

    int exitCode = 0;
    if (g_selfTest) {
        exitCode = RunSelfTest(shader);
    } else {
        SetCursorCaptured(window, true);
        PrintHelp();

        while (!glfwWindowShouldClose(window)) {
            const float currentFrame = static_cast<float>(glfwGetTime());
            deltaTime = currentFrame - lastFrame;
            lastFrame = currentFrame;

            processInput(window);
            if (isRecording) {
                recordedPositions.push_back(cameraPos);
                recordedFronts.push_back(cameraFront);
            }
            RenderFrame(shader);
            PresentCanvas(window);
            UpdateWindowTitle(window);

            if (g_testFrames > 0) { // hidden test hooks (drive the real handlers)
                static int frame = 0;
                ++frame;
                for (const TestStep& st : g_testSteps) {
                    if (st.frame != frame) continue;
                    std::cout << "[test] frame " << frame << ": " << st.action << "\n";
                    if (st.action == "click")        HandleCanvasClick(st.x, st.y);
                    else if (st.action == "shot")    SaveWindowShot(window, g_testShot, frame);
                    else if (st.action == "TAB")     OnKeyPress(window, GLFW_KEY_TAB, 0);
                    else if (st.action == "LEFT")    OnKeyPress(window, GLFW_KEY_LEFT, 0);
                    else if (st.action == "RIGHT")   OnKeyPress(window, GLFW_KEY_RIGHT, 0);
                    else if (st.action == "SHIFT+R") OnKeyPress(window, GLFW_KEY_R, GLFW_MOD_SHIFT);
                    else if (st.action == "yaw")     SetCameraPose(cameraPos, glm::vec3(glm::rotate(glm::mat4(1.0f), glm::radians(st.x), glm::vec3(0, 1, 0)) * glm::vec4(cameraFront, 0.0f)), cameraUp);
                    else if (st.action == "move")    cameraPos += glm::vec3(st.x, st.y, 0.0f);
                    else if (st.action.size() == 1 && std::isalpha((unsigned char)st.action[0]))
                        OnKeyPress(window, GLFW_KEY_A + (std::toupper((unsigned char)st.action[0]) - 'A'), 0);
                }
                if (frame >= g_testFrames) {
                    if (!g_testShot.empty()) SaveWindowShot(window, g_testShot, -1);
                    glfwSetWindowShouldClose(window, true);
                }
            }
            glfwSwapBuffers(window);
            glfwPollEvents();
        }
    }

    glDeleteVertexArrays(1, &terrainVAO);
    glDeleteBuffers(1, &terrainVBO);
    glDeleteBuffers(1, &terrainEBO);
    glfwTerminate();
    return exitCode;
}

void framebuffer_size_callback(GLFWwindow* /*window*/, int /*width*/, int /*height*/)
{
    // Nothing to do: the fixed-size canvas is scaled into the window every frame.
}

// Continuous input (held keys): movement. One-press actions are in OnKeyPress().
void processInput(GLFWwindow* window)
{
    const float cameraSpeed = 300.5f * deltaTime;
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
        glfwSetWindowShouldClose(window, true);
    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
        cameraPos += cameraSpeed * cameraFront;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
        cameraPos -= cameraSpeed * cameraFront;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
        cameraPos -= glm::normalize(glm::cross(cameraFront, cameraUp)) * cameraSpeed;
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
        cameraPos += glm::normalize(glm::cross(cameraFront, cameraUp)) * cameraSpeed;
}

// One action per key press (called from the GLFW key callback, and by the test hooks).
void OnKeyPress(GLFWwindow* window, int key, int mods)
{
    const bool shift = (mods & GLFW_MOD_SHIFT) != 0;
    switch (key) {
    case GLFW_KEY_H: PrintHelp(); break;
    case GLFW_KEY_X:
        std::cout << "Camera position " << Fmt(cameraPos) << ", front " << Fmt(cameraFront) << ", FOV " << fov << "\n";
        break;
    case GLFW_KEY_F:
        fov = DEFAULT_FOV;
        std::cout << "Field of view reset to " << fov << " deg\n";
        break;

    case GLFW_KEY_K: // localize from the right view (runs on the next rendered frame)
        if (isRecording) AddRecordedFrame();
        requestLocalize = true;
        break;

    case GLFW_KEY_T: // toggle true / estimated pose
        if (!hasComputedPose) {
            std::cout << "[T] No estimated pose yet - press K (or C) first.\n";
        } else {
            useComputedPose = !useComputedPose;
            const CameraPose& p = useComputedPose ? computedPose : originalPose;
            SetCameraPose(p.position, p.front, p.up);
            std::cout << (useComputedPose ? "[T] Showing the estimated camera pose.\n" : "[T] Showing the true camera pose.\n");
        }
        break;

    case GLFW_KEY_C: computeCameraPose(); break; // pose from picked pairs

    case GLFW_KEY_R:
        if (shift) { // Shift+R: playback of saved frames
            if (framePlaybackMode) {
                framePlaybackMode = false;
                std::cout << "[PLAY] Playback stopped\n";
            } else if (!savedFrames.empty()) {
                framePlaybackMode = true;
                framePlaybackIndex = 0;
                std::cout << "[PLAY] Playback started (" << savedFrames.size() << " frames, Left/Right to step)\n";
            } else {
                std::cout << "[PLAY] No saved frames: press R to record, then K or B to save frames.\n";
            }
        } else {     // R: record the camera path
            isRecording = !isRecording;
            if (isRecording) {
                recordedPositions.clear();
                recordedFronts.clear();
                std::cout << "[REC] Recording started (K or B also save a frame for playback)\n";
            } else {
                std::cout << "[REC] Recording stopped (" << recordedPositions.size() << " path points)\n";
            }
        }
        break;

    case GLFW_KEY_TAB: SetCursorCaptured(window, !cursorCaptured); break;

    case GLFW_KEY_B: // ORB feature overlay
        if (isRecording) AddRecordedFrame();
        showKeypointsOverlay = !showKeypointsOverlay;
        if (showKeypointsOverlay) {
            requestDetectKeypoints = true;
            std::cout << "[B] Feature overlay on\n";
        } else {
            kpOverlay.clear();
            std::cout << "[B] Feature overlay off\n";
        }
        break;

    case GLFW_KEY_N: requestSaveCapture = true; break; // save the right view

    case GLFW_KEY_RIGHT:
    case GLFW_KEY_LEFT:
        if (framePlaybackMode) {
            if (key == GLFW_KEY_RIGHT && framePlaybackIndex + 1 < (int)savedFrames.size()) ++framePlaybackIndex;
            if (key == GLFW_KEY_LEFT && framePlaybackIndex > 0) --framePlaybackIndex;
            std::cout << "[PLAY] Frame " << framePlaybackIndex + 1 << " / " << savedFrames.size() << "\n";
        }
        break;

    case GLFW_KEY_P: // picking mode
        PickingMode = !PickingMode;
        SetCursorCaptured(window, !PickingMode);
        std::cout << (PickingMode ? "[P] Picking on: click the RIGHT view to add 3D-2D pairs (left view: markers)\n"
                                  : "[P] Picking off\n");
        break;
    default: break;
    }
}

void key_callback(GLFWwindow* window, int key, int /*scancode*/, int action, int mods)
{
    if (action == GLFW_PRESS) OnKeyPress(window, key, mods);
}

void mouse_callback(GLFWwindow* /*window*/, double xposIn, double yposIn)
{
    if (!cursorCaptured) { firstMouse = true; return; } // free cursor: don't rotate the camera

    const float xpos = static_cast<float>(xposIn);
    const float ypos = static_cast<float>(yposIn);
    if (firstMouse) {
        lastX = xpos;
        lastY = ypos;
        firstMouse = false;
    }
    float xoffset = xpos - lastX;
    float yoffset = lastY - ypos;
    lastX = xpos;
    lastY = ypos;

    const float sensitivity = 0.1f;
    yaw   += xoffset * sensitivity;
    pitch += yoffset * sensitivity;
    pitch = std::clamp(pitch, -89.0f, 89.0f);

    glm::vec3 front;
    front.x = cos(glm::radians(yaw)) * cos(glm::radians(pitch));
    front.y = sin(glm::radians(pitch));
    front.z = sin(glm::radians(yaw)) * cos(glm::radians(pitch));
    cameraFront = glm::normalize(front);
}

void scroll_callback(GLFWwindow* /*window*/, double /*xoffset*/, double yoffset)
{
    fov = std::clamp(fov - (float)yoffset, 20.0f, 120.0f);
}

// Ray through a pixel of one view (canvas pixel coords inside that view, origin top-left).
glm::vec3 ViewRayDirection(float localX, float y, const glm::mat4& view)
{
    const float x_ndc = (2.0f * localX) / VIEW_W - 1.0f;
    const float y_ndc = 1.0f - (2.0f * y) / SCR_HEIGHT;
    glm::vec4 ray_eye = glm::inverse(ViewProjection()) * glm::vec4(x_ndc, y_ndc, -1.0f, 1.0f);
    ray_eye.z = -1.0f;
    ray_eye.w = 0.0f;
    return glm::normalize(glm::vec3(glm::inverse(view) * ray_eye));
}

// Picking: LEFT view adds a 3D marker, RIGHT view adds a 3D-2D pair (saved to the CSV).
void HandleCanvasClick(float x, float y)
{
    if (x < VIEW_W) {
        const glm::vec3 ray_world = ViewRayDirection(x, y, LeftViewMatrix());
        const glm::mat4 invModel = glm::inverse(LeftModelMatrix());
        const glm::vec3 o = glm::vec3(invModel * glm::vec4(LeftCameraPos(), 1.0f));
        const glm::vec3 d = glm::normalize(glm::vec3(invModel * glm::vec4(ray_world, 0.0f)));
        glm::vec3 hit;
        if (RaycastTerrain(o, d, hit)) {
            markersLeft.push_back({hit, colorPaletteLeft[colorIndexLeft++ % colorPaletteLeft.size()]});
            std::cout << "[LEFT] Marker at " << Fmt(hit) << "\n";
        } else {
            std::cout << "[LEFT] No intersection with the terrain.\n";
        }
    } else {
        const float localX = x - VIEW_W;
        glm::vec3 hit;
        if (RaycastTerrain(cameraPos, ViewRayDirection(localX, y, RightViewMatrix()), hit)) {
            if (pairsFromK) { // start a fresh set: C should use only your own picks
                coloredPointsLeft.clear(); image2DPointsRight.clear(); coloredPointsRight.clear();
                pairsFromK = false;
            }
            const glm::vec3 color = colorPaletteRight[colorIndexRight++ % colorPaletteRight.size()];
            const cv::Point2f imgPt(localX, y);           // RIGHT-view pixel (for PnP)
            coloredPointsRight.push_back({hit, color});   // marker in the right view
            coloredPointsLeft.push_back({hit, color});    // same 3D point in the left view
            image2DPointsRight.push_back(imgPt);
            appendCorrespondence(hit, imgPt);
            ++counter;
            std::cout << "[RIGHT] Pair #" << counter << ": 3D " << Fmt(hit) << " <-> pixel (" << imgPt.x << ", " << imgPt.y << ")\n";
        } else {
            std::cout << "[RIGHT] No intersection with the terrain.\n";
        }
    }
}

void mouse_button_callback(GLFWwindow* window, int button, int action, int /*mods*/)
{
    if (button != GLFW_MOUSE_BUTTON_LEFT || action != GLFW_PRESS || !PickingMode) return;
    double cx = 0, cy = 0;
    glfwGetCursorPos(window, &cx, &cy);
    float x = 0, y = 0;
    if (CursorToCanvas(window, cx, cy, x, y)) HandleCanvasClick(x, y);
}

bool RayIntersectsTriangle(
    const glm::vec3 &orig, const glm::vec3 &dir,
    const glm::vec3 &v0, const glm::vec3 &v1, const glm::vec3 &v2,
    float &t, glm::vec3 &hitPoint)
{
    const float EPSILON = 0.0000000001f;
    glm::vec3 edge1 = v1 - v0;
    glm::vec3 edge2 = v2 - v0;
    glm::vec3 h = glm::cross(dir, edge2);
    float a = glm::dot(edge1, h);
    if (fabs(a) < EPSILON)
        return false;

    float f = 1.0f / a;
    glm::vec3 s = orig - v0;
    float u = f * glm::dot(s, h);
    if (u < 0.0f || u > 1.0f)
        return false;

    glm::vec3 q = glm::cross(s, edge1);
    float v = f * glm::dot(dir, q);
    if (v < 0.0f || u + v > 1.0f)
        return false;

    t = f * glm::dot(edge2, q);
    if (t > EPSILON)
    {
        hitPoint = orig + dir * t;
        return true;
    }

    return false;
}
