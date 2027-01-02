// Host-only test of the diagnostic decision path. No device or model required.
#include "PcControls.hpp"
#include <cassert>
#include <limits>

namespace {
using namespace KirinFullNpu;
class FakeDevice final : public Backend {
public:
    bool probe(const Graph& graph, std::string& error) override {
        assert(graph.path.empty() && graph.probeData && graph.probeBytes == 4);
        assert(graph.aliases.at("y") == "slice" && graph.name == "check_mixed");
        error = failure;
        return failure.empty();
    }
    bool run(const Graph&, const std::vector<View>& inputs, std::vector<std::vector<float>>& outputs,
             std::string& error) override {
        assert(inputs.size() == 1 && inputs[0].elements == 768);
        assert(static_cast<const float*>(inputs[0].data)[767] == -3.0f);
        if (runFailure) {
            error = "step=OH_NNExecutor_RunSync ret=OH_NN_FAILED(1)";
            return false;
        }
        outputs = {values};
        return true;
    }
    void release() override { assert(false); }
    std::vector<float> values;
    std::string failure;
    bool runFailure = false;
};
} // namespace

int main() {
    FakeDevice device;
    std::vector<float> input(768), expected(720, 1.0f);
    input.back() = -3.0f;
    expected.front() = 50000.0f;
    const PcControls::Control check{"mixed",
                                    reinterpret_cast<const uint8_t*>("IMOD"),
                                    4,
                                    reinterpret_cast<const uint8_t*>(input.data()),
                                    reinterpret_cast<const uint8_t*>(expected.data()),
                                    240,
                                    "slice"};
    std::string error;
    auto result = [&] { return PcControls::check(device, check, error); };
    device.failure = "step=OH_NNExecutor_Construct result=nullptr compatibility=1 source=probe";
    assert(result() == "construct_null");
    assert(PcControls::field(error, "compatibility") == "1");
    device.failure = "step=OH_NNCompilation_Build ret=OH_NN_MEMORY_ERROR(2)";
    assert(result() == "OH_NNCompilation_Build/OH_NN_MEMORY_ERROR(2)");
    device.failure.clear();
    device.runFailure = true;
    assert(result() == "run_failed");
    device.runFailure = false;
    assert(result() == "bad_shape");
    device.values = expected;
    assert(result() == "run_ok");
    // A large first row must not mask a mismatch in a smaller row.
    device.values.back() += 0.01f;
    assert(result() == "mismatch");
    device.values.back() = std::numeric_limits<float>::quiet_NaN();
    assert(result() == "nonfinite");
}
