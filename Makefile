BUILD_DIR := build
BIN       := $(BUILD_DIR)/nn

.PHONY: all run clean debug test

all: $(BUILD_DIR)/build.ninja
	cmake --build $(BUILD_DIR)

$(BUILD_DIR)/build.ninja:
	cmake -S . -B $(BUILD_DIR) -G Ninja -DCMAKE_BUILD_TYPE=Debug

run: all
	./$(BIN)

debug: all
	ASAN_OPTIONS=detect_leaks=0 gdb $(BIN)

clean:
	rm -rf $(BUILD_DIR)

test: all
	ctest --test-dir $(BUILD_DIR) --output-on-failure

