CXX      := g++
CXXFLAGS := -std=c++20 -Wall -Wextra -Wpedantic -g -fsanitize=address,undefined
BIN      := build/nn
SRCS     := $(wildcard *.cpp)
HDRS     := $(wildcard *.hpp)

.PHONY: all run clean debug

all: $(BIN)

$(BIN): $(SRCS) $(HDRS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(SRCS) -o $@

run: $(BIN)
	./$(BIN)

clean:
	rm -rf build

debug: $(BIN)
	ASAN_OPTIONS=detect_leaks=0 gdb $(BIN)
