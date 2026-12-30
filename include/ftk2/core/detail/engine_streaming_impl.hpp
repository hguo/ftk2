#pragma once
// Auto-generated from engine.hpp split -- streaming methods
#include <ftk2/core/engine_fwd.hpp>
#include <ftk2/core/detail/engine_cpu_impl.hpp>

namespace ftk2 {

template <typename T, typename PredicateType, typename IDType>
void SimplicialEngine<T, PredicateType, IDType>::execute_stream(ftk::stream<ftk::native_storage>& s, const std::vector<std::string>& var_names) {
    int n_timesteps = s.total_timesteps();
    if (n_timesteps < 2) return;

    std::vector<std::string> resolved_vars = var_names;
    if (resolved_vars.empty()) {
        if constexpr (std::is_same_v<PredicateType, ContourPredicate<T>>) resolved_vars = {predicate_.var_name};
        else if constexpr (std::is_same_v<PredicateType, CriticalPointPredicate<m, T>>) {
            for(int i=0; i<m; ++i) resolved_vars.push_back(predicate_.var_names[i]);
            if (!predicate_.scalar_var_name.empty()) resolved_vars.push_back(predicate_.scalar_var_name);
        } else if constexpr (std::is_same_v<PredicateType, FiberPredicate<T>>) {
            resolved_vars = {predicate_.var_names[0], predicate_.var_names[1]};
        } else if constexpr (std::is_same_v<PredicateType, TDGLVortexPredicate<T>>) {
            resolved_vars = {predicate_.re_name, predicate_.im_name};
        } else if constexpr (has_var_names_v<PredicateType>) {
            for(int i=0; i<m; ++i) resolved_vars.push_back(predicate_.var_names[i]);
        }
    }

    clear_results();
    auto group_prev = s.read(0);
    for (int t = 0; t < n_timesteps - 1; ++t) {
        auto group_curr = s.read(t + 1);
        
        std::map<std::string, ftk::ndarray<T>> slab_data;
        std::vector<uint64_t> spatial_dims;
        bool dims_set = false;

        for (const auto& name : resolved_vars) {
            const auto& arr_prev = group_prev->template get_ref<T>(name);
            const auto& arr_curr = group_curr->template get_ref<T>(name);
            
            if (!dims_set) {
                auto shape = arr_prev.shapef();
                for (auto d : shape) spatial_dims.push_back(d);
                dims_set = true;
            }

            std::vector<size_t> slab_shape = arr_prev.shapef();
            slab_shape.push_back(2);
            ftk::ndarray<T> arr_slab(slab_shape);
            size_t n_spatial = arr_prev.nelem();
            for (size_t i = 0; i < n_spatial; ++i) {
                arr_slab[i] = arr_prev[i];
                arr_slab[i + n_spatial] = arr_curr[i];
            }
            slab_data[name] = std::move(arr_slab);
        }

        std::vector<uint64_t> local_dims = spatial_dims; local_dims.push_back(2);
        std::vector<uint64_t> offset(spatial_dims.size(), 0); offset.push_back(t);
        std::vector<uint64_t> global_dims = spatial_dims; global_dims.push_back(n_timesteps);
        
        auto slab_mesh = std::make_shared<RegularSimplicialMesh>(local_dims, offset, global_dims);
        feed(slab_mesh, slab_data, resolved_vars);

        group_prev = group_curr;
    }
}

} // namespace ftk2
