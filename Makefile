workspaceFolder = .

# Detect OS
ifeq ($(OS),Windows_NT) # Windows
    CPPFLAGS = g++ --std=c++17 -fdiagnostics-color=always -Wall -g \
        -I${workspaceFolder}/includes \
        -I${workspaceFolder}/src \
        -I"C:/msys64/ucrt64/include/opencv4"

            # add this so src/glad.c rule works on Windows
    CFLAGS = gcc -std=c11 -Wall -g \
        -I${workspaceFolder}/includes \
        -I${workspaceFolder}/src \
        -I"C:/msys64/ucrt64/include/opencv4"

    CLIBS = -L${workspaceFolder}/lib/windows \
        -L"C:/msys64/ucrt64/lib"

    LDFLAGS = -lglfw3dll -lopengl32 -lglu32 -lgdi32 \
        -lopencv_calib3d -lopencv_core -lopencv_imgcodecs -lopencv_imgproc \
        -lopencv_features2d -lopencv_flann
    all: copy_lib_w copy_res_w build
else
    UNAME_S := $(shell uname -s)
    ifeq ($(UNAME_S), Darwin) # macOS
        OPENCV_CFLAGS := $(shell pkg-config --cflags opencv4)
        OPENCV_LIBDIR := $(shell pkg-config --variable=libdir opencv4)
        CPPFLAGS = clang++ -std=c++17 -fcolor-diagnostics -fansi-escape-codes -Wall -g -I${workspaceFolder}/include -I${workspaceFolder}/src $(OPENCV_CFLAGS)
        CFLAGS = clang -std=c11 -Wall -g -I${workspaceFolder}/include -I${workspaceFolder}/src
        # Prefer Homebrew's GLFW (macOS often blocks the bundled, quarantined dylib);
        # fall back to the bundled copy if `brew install glfw` hasn't been done.
        GLFW_BREW_LIBS := $(shell pkg-config --libs glfw3 2>/dev/null)
        ifneq ($(GLFW_BREW_LIBS),)
            GLFW_LIBS = $(GLFW_BREW_LIBS)
        else
            GLFW_LIBS = -L${workspaceFolder}/lib/macOS ${workspaceFolder}/bin/libglfw.3.dylib
        endif
        CLIBS = $(GLFW_LIBS) -L$(OPENCV_LIBDIR)
        LDFLAGS = -framework OpenGL -framework Cocoa -framework IOKit -framework CoreVideo -framework CoreFoundation -Wno-deprecated -Wl,-rpath,. \
            -lopencv_calib3d -lopencv_core -lopencv_imgcodecs -lopencv_imgproc -lopencv_features2d -lopencv_flann
        all: copy_lib_m copy_res_m copy_data build
    else ifeq ($(UNAME_S), Linux) # Linux
        OPENCV_CFLAGS := $(shell pkg-config --cflags opencv4)
        CPPFLAGS = g++ --std=c++17 -fdiagnostics-color=always -Wall -g -I${workspaceFolder}/include -I${workspaceFolder}/src $(OPENCV_CFLAGS)
        CFLAGS = gcc -std=c11 -Wall -g -I${workspaceFolder}/include -I${workspaceFolder}/src
        CLIBS = -L${workspaceFolder}/lib/linux
        LDFLAGS = -lglfw -lGL -lX11 -lpthread -lXrandr -lXi -ldl \
            -lopencv_calib3d -lopencv_core -lopencv_imgcodecs -lopencv_imgproc -lopencv_features2d -lopencv_flann
        all: copy_lib_l copy_res_l copy_data build
    else
        $(error Unsupported OS: $(UNAME_S))
    endif
endif

# Source and object files
SRC_FILES = $(wildcard ${workspaceFolder}/src/*.cpp)
OBJ_FILES = $(patsubst ${workspaceFolder}/src/%.cpp, ${workspaceFolder}/bin/%.o, $(SRC_FILES)) ${workspaceFolder}/bin/glad.o

# Rule to compile .o files from .cpp files
${workspaceFolder}/bin/%.o: ${workspaceFolder}/src/%.cpp | $(workspaceFolder)/bin
	$(CPPFLAGS) -c $< -o $@

# Rule to compile glad.o
${workspaceFolder}/bin/glad.o: ${workspaceFolder}/src/glad.c | $(workspaceFolder)/bin
	$(CFLAGS) -c $< -o $@

build: $(OBJ_FILES) | $(workspaceFolder)/bin
	$(CPPFLAGS) $(CLIBS) $(OBJ_FILES) -o ${workspaceFolder}/bin/main $(LDFLAGS)

# Copy library and resources (MacOS)
copy_lib_m:
	@echo "Copying library for MacOS..."
	cp -rf ${workspaceFolder}/lib/macOS/libglfw.3.dylib ${workspaceFolder}/bin/libglfw.3.dylib

copy_res_m:
	@echo "Copying resources for MacOS..."
	mkdir -p ${workspaceFolder}/bin/res && cp -rf ${workspaceFolder}/src/res/* ${workspaceFolder}/bin/res

# Copy dataset (snapshots, heightmaps, correspondences) next to the binary (macOS / Linux).
# Existing files are kept, so pairs you add with picking survive a rebuild.
# Use `make reset-data` to restore the original dataset.
copy_data:
	@echo "Copying dataset..."
	mkdir -p ${workspaceFolder}/bin/res
	rsync -a --ignore-existing --exclude .DS_Store ${workspaceFolder}/dataset/snaps1 ${workspaceFolder}/dataset/snaps2 ${workspaceFolder}/dataset/heightmap1.png ${workspaceFolder}/dataset/heightmap2.png ${workspaceFolder}/bin/res/
	rsync -a --ignore-existing ${workspaceFolder}/dataset/correspondences1.csv ${workspaceFolder}/dataset/correspondences2.csv ${workspaceFolder}/bin/

# Copy library and resources (Windows)
copy_lib_w:
	@echo "Copying library for Windows..."
	xcopy /D /I ${workspaceFolder}\lib\windows\glfw3.dll ${workspaceFolder}\bin\

copy_res_w:
	@echo "Copying resources for Windows..."
	xcopy /E /I /Y ${workspaceFolder}\src\res ${workspaceFolder}\bin\res

# Copy library and resources (Linux)
copy_lib_l:
	@echo "Copying library for Linux... [Skipped!]"
	# cp -rf ${workspaceFolder}/lib/linux/* ${workspaceFolder}/bin/

copy_res_l:
	@echo "Copying resources for Linux..."
	mkdir -p ${workspaceFolder}/bin/res && cp -rf ${workspaceFolder}/src/res/* ${workspaceFolder}/bin/res

# ---------------------------------------------------------------------------
# Convenience targets
#   make run              build and start the viewer (map 2)
#   make run MAP=1        ... with terrain / dataset 1
#   make selftest         build and run the automatic localization accuracy test
#   make reset-data       restore bin/ dataset files from dataset/ (drops added pairs)
#   make clean            remove compiled objects and the binary
# ---------------------------------------------------------------------------
MAP ?= 2

run: all
	cd ${workspaceFolder}/bin && ./main --map $(MAP)

selftest: all
	cd ${workspaceFolder}/bin && ./main --map $(MAP) --selftest

reset-data:
	rm -rf ${workspaceFolder}/bin/res/snaps1 ${workspaceFolder}/bin/res/snaps2 ${workspaceFolder}/bin/correspondences1.csv ${workspaceFolder}/bin/correspondences2.csv
	$(MAKE) copy_data

clean:
	rm -f ${workspaceFolder}/bin/*.o ${workspaceFolder}/bin/main ${workspaceFolder}/bin/main.exe

# Parallel build (add -jN option to run with N jobs)
.PHONY: all build run selftest reset-data clean copy_data copy_lib_m copy_res_m copy_lib_w copy_res_w copy_lib_l copy_res_l
