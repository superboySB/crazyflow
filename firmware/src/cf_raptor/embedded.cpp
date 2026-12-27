// RLtools defines free functions in its headers. Keep the two users in
// one translation unit and compile the pinned mc_raptor.cpp unchanged.
#include "mc_raptor.cpp"
#ifdef CF_CUSTOM_HEADER
#include "policy.hpp"
#endif

namespace {
class Policy {
#ifdef CF_CUSTOM_HEADER
    static_assert(cf_policy::observation_size == 22 && cf_policy::action_size == 4);
    float hidden[cf_policy::hidden_size]{};
public:
    static constexpr int backend = 1;
    void reset() { cf_policy::reset(hidden); }
    void step(const float *obs, float *out) { cf_policy::step(obs, hidden, out); }
#else
    // The same RLtools policy and one-step evaluation as Raptor::test_policy().
    using Device = rlt::devices::DefaultCPU;
    using TI = Device::index_t;
    using Model = MC_RAPTOR_POLICY_NAMESPACE::TYPE::template CHANGE_BATCH_SIZE<TI, 1>
                  ::template CHANGE_SEQUENCE_LENGTH<TI, 1>;
    template <TI N>
    using Tensor = rlt::Tensor<rlt::tensor::Specification<float, TI, rlt::tensor::Shape<TI, 1, N>, false>>;
    Device device{};
    Device::SPEC::RANDOM::ENGINE<> rng{};
    Model::Buffer<false> buffers{};
    Model::State<false> state{};
    rlt::Mode<rlt::mode::Evaluation<>> mode{};
public:
    static constexpr int backend = 0;
    void reset() { rlt::reset(device, MC_RAPTOR_POLICY_NAMESPACE::module, state, rng); }
    void step(const float *obs, float *out)
    {
        Tensor<22> x;
        Tensor<4> y;
        std::copy_n(obs, 22, x._data);
        rlt::evaluate_step(device, MC_RAPTOR_POLICY_NAMESPACE::module, x, state, y, buffers, rng, mode);
        std::copy_n(y._data, 4, out);
    }
#endif
};

Policy direct;
} // namespace

void cf_policy_reset() { direct.reset(); }
int cf_policy_backend() { return Policy::backend; }
void cf_policy_step(const float *obs, float *out) { direct.step(obs, out); }
