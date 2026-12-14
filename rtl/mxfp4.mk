# The MXFP4 block dot-product unit (runtime R12). Separate from the FP16
# units: it does not touch rtl/src, their corpora or their artifacts.
VERILATOR ?= verilator
YOSYS ?= yosys
export VERILATOR YOSYS
RTL_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD := $(RTL_ROOT)/build/mxfp4
SOURCES := $(RTL_ROOT)/mxfp4/src/mxfp4_block_dot.sv $(RTL_ROOT)/mxfp4/src/mxfp4_accumulate.sv $(RTL_ROOT)/mxfp4/src/mxfp4_dot_unit.sv
VECTORS := $(RTL_ROOT)/mxfp4/vectors/mxfp4-dot.txt
TOP := mxfp4_dot_unit

.PHONY: lint build test mutants synth analysis clean
lint:
	$(VERILATOR) --lint-only --Wall --top-module $(TOP) $(SOURCES)
build: lint
	mkdir -p $(BUILD)/obj
	$(VERILATOR) --cc --exe --build --Wall --top-module $(TOP) -Mdir $(BUILD)/obj -o mxfp4_sim -CFLAGS '-std=c++17' $(SOURCES) $(RTL_ROOT)/mxfp4/sim/main.cpp
test: build
	$(BUILD)/obj/mxfp4_sim $(VECTORS) $(BUILD)/failures.txt
# Four deliberately broken copies of the RTL; the testbench must reject each.
mutants: build
	node $(RTL_ROOT)/mxfp4/mutants.mjs
synth:
	mkdir -p $(BUILD)
	cd $(RTL_ROOT) && $(YOSYS) -Q -T -l build/mxfp4/synthesis.log -s mxfp4/synth.ys
# Nangate45 mapping and timing with the pinned tools (manual; see mxfp4/analyze.mjs).
analysis:
	cd $(RTL_ROOT)/.. && node rtl/mxfp4/analyze.mjs
clean:
	rm -rf $(BUILD)
