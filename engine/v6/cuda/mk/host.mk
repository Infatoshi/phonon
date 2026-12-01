# Host-side (CPU only) engine pieces: tokenizer, WAV decode, HTTP server.
ENGINE_CPP += src/tokenizer.cpp src/wav.cpp src/http.cpp
TESTS      += $(BUILD)/test_tokenizer $(BUILD)/test_wav $(BUILD)/test_http

# numpy's interp loop has no FMA; keep the resampler bit-exact even if CXXFLAGS gain -march=native.
$(BUILD)/wav.o: CXXFLAGS += -ffp-contract=off
$(BUILD)/tokenizer.o: src/unicode_tables.inc

$(BUILD)/test_tokenizer: $(BUILD)/tests/test_tokenizer.o $(BUILD)/tokenizer.o
	$(CXX) -O2 -o $@ $^ -lpthread
$(BUILD)/test_wav: $(BUILD)/tests/test_wav.o $(BUILD)/wav.o
	$(CXX) -O2 -o $@ $^ -lpthread
$(BUILD)/test_http: $(BUILD)/tests/test_http.o $(BUILD)/http.o
	$(CXX) -O2 -o $@ $^ -lpthread

# Regenerate src/unicode_tables.inc (needs UCD 16.0.0 + 15.0.0 files; see ref/gen_unicode_tables.cpp).
UCD16 ?= /tmp/ucd16
UCD15 ?= /tmp/ucd15
.PHONY: unicode_tables
unicode_tables:
	@mkdir -p $(BUILD)
	$(CXX) -O2 -std=c++17 -o $(BUILD)/gen_unicode_tables ref/gen_unicode_tables.cpp
	$(BUILD)/gen_unicode_tables $(UCD16) $(UCD15) > src/unicode_tables.inc
