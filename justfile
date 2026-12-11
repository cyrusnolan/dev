build preset="debug":
  test -f build/{{preset}}/build.ninja || cmake --preset {{preset}}
  cmake --build --preset {{preset}}

test preset="debug": (build preset)
  ctest --preset {{preset}}

run preset="debug": (build preset)
  ./build/{{preset}}/nn

bench: (build "release")
  ./build/release/bench

debug: (build "debug")
  ASAN_OPTIONS=detect_leaks=0 gdb ./build/debug/nn

clean:
  rm -rf build/

