CXX      := g++
CXXFLAGS := -std=c++20 -Wall -Wextra -Wpedantic -g -fsanitize=address,undefined
BIN      := build/nn
SRCS     := $(wildcard *.cpp)
OBJS     := $(SRCS:%.cpp=build/%.o)
DEPFLAGS := -MMD -MP

.PHONY: all run clean debug

all: $(BIN)

build/%.o: %.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

$(BIN): $(OBJS)
	$(CXX) $(CXXFLAGS) $^ -o $@

run: $(BIN)
	./$(BIN)

clean:
	rm -rf build

debug: $(BIN)
	ASAN_OPTIONS=detect_leaks=0 gdb $(BIN)

-include $(OBJS:.o=.d)

