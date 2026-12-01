# phonon_metal: Objective-C++17 + Metal (shaders compile at startup from shared.h, v6.metal, audio.metal)
CXX      ?= clang++
CXXFLAGS ?= -O3 -std=c++17 -ObjC++ -fobjc-arc -Wall -Wextra -Wno-unused-parameter
FRAMEWORKS = -framework Foundation -framework Metal -framework Accelerate

SRC  = main.mm engine.mm decoder.mm audio.mm gpu.mm pager.mm server.mm bench.mm tokenizer.mm
OBJ  = $(SRC:.mm=.o)
HDR  = shared.h gpu.hpp pager.hpp decoder.hpp audio.hpp engine.hpp server.hpp bench.hpp tokenizer.hpp

phonon_metal: $(OBJ)
	$(CXX) $(CXXFLAGS) $(OBJ) $(FRAMEWORKS) -o $@

%.o: %.mm $(HDR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

tok_test: tok_test.mm tokenizer.mm tokenizer.hpp
	$(CXX) $(CXXFLAGS) tok_test.mm tokenizer.mm -framework Foundation -o $@

clean:
	rm -f $(OBJ) phonon_metal tok_test

.PHONY: clean
