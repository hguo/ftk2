#pragma once
// Auto-generated from engine.hpp split -- CUDA methods
#include <ftk2/core/engine_fwd.hpp>

#if FTK_HAVE_CUDA && defined(__CUDACC__)
namespace ftk2 {

template <typename T, typename PredicateType, typename IDType>
void SimplicialEngine<T, PredicateType, IDType>::execute_cuda(const std::map<std::string, ftk::ndarray<T>>& data, const std::vector<std::string>& var_names) {
    auto reg_mesh = std::dynamic_pointer_cast<RegularSimplicialMesh>(mesh_);
    if (reg_mesh) { execute_cuda_regular(reg_mesh, data, var_names); return; }

    auto unst_mesh = std::dynamic_pointer_cast<UnstructuredSimplicialMesh>(mesh_);
    if (unst_mesh) { execute_cuda_unstructured(unst_mesh, data, var_names); return; }

    auto ext_mesh = std::dynamic_pointer_cast<ExtrudedSimplicialMesh>(mesh_);
    if (ext_mesh) { execute_cuda_extruded(ext_mesh, data, var_names); return; }
}

template <typename T, typename PredicateType, typename IDType>
void SimplicialEngine<T, PredicateType, IDType>::execute_cuda_streaming(ftk::stream<ftk::native_storage>& stream,
                            std::shared_ptr<Mesh> spatial_mesh,
                            const std::vector<std::string>& var_names) {
    auto reg_mesh = std::dynamic_pointer_cast<RegularSimplicialMesh>(spatial_mesh);
    if (reg_mesh) {
        execute_cuda_streaming_regular(stream, reg_mesh, var_names);
        return;
    }

    throw std::runtime_error("Streaming CUDA execution only supports regular meshes currently");
}

template <typename T, typename PredicateType, typename IDType>
void SimplicialEngine<T, PredicateType, IDType>::execute_cuda_regular(std::shared_ptr<RegularSimplicialMesh> reg_mesh, const std::map<std::string, ftk::ndarray<T>>& data, const std::vector<std::string>& var_names) {
    auto t_start = std::chrono::high_resolution_clock::now();
    clear_results();

    RegularSimplicialMeshDevice d_mesh; d_mesh.ndims = reg_mesh->get_total_dimension();
    auto l_dims = reg_mesh->get_local_dims(); auto off = reg_mesh->get_offset(); auto g_dims = reg_mesh->get_global_dims();
    for(int i=0; i<4; ++i) { 
        d_mesh.local_dims[i] = (i < d_mesh.ndims) ? l_dims[i] : 1; 
        d_mesh.offset[i] = (i < d_mesh.ndims) ? off[i] : 0; 
        d_mesh.global_dims[i] = (i < d_mesh.ndims) ? g_dims[i] : 1; 
    }

    std::vector<std::string> vars = var_names;
    if (vars.empty()) {
        if constexpr (std::is_same_v<PredicateType, ContourPredicate<T>>) { vars = {predicate_.var_name}; }
        else if constexpr (std::is_same_v<PredicateType, CriticalPointPredicate<m, T>>) {
            for(int i=0; i<m; ++i) vars.push_back(predicate_.var_names[i]);
            if (!predicate_.scalar_var_name.empty()) vars.push_back(predicate_.scalar_var_name);
        } else if constexpr (std::is_same_v<PredicateType, FiberPredicate<T>>) {
            vars = {predicate_.var_names[0], predicate_.var_names[1]};
        } else if constexpr (std::is_same_v<PredicateType, TDGLVortexPredicate<T>>) {
            vars = {predicate_.re_name, predicate_.im_name};
        } else if constexpr (has_var_names_v<PredicateType>) {
            for(int i=0; i<m; ++i) vars.push_back(predicate_.var_names[i]);
        }
    }

    // Upload arrays to device using ndarray's built-in CUDA support
    std::vector<ftk::ndarray<T>> device_arrays;
    std::vector<CudaDataView<T>> h_views;

    for (const auto& name : vars) {
        // Make a copy and upload to device
        ftk::ndarray<T> arr = data.at(name);
        arr.copy_to_device(ftk::NDARRAY_DEVICE_CUDA, 0);

        CudaDataView<T> view;
        view.data = static_cast<T*>(arr.get_devptr());
        auto lattice = arr.get_lattice(); view.ndims = arr.nd();
        for(int i=0; i<4; ++i) {
            view.dims[i] = (i < arr.nd()) ? arr.dimf(i) : 1;
            view.s[i] = (i < arr.nd()) ? lattice.prod_[arr.nd() - 1 - i] : 0;
        }
        h_views.push_back(view);
        device_arrays.push_back(std::move(arr));  // Keep array alive
    }

    CudaDataView<T>* d_views;
    CUDA_CHECK(cudaMalloc(&d_views, h_views.size() * sizeof(CudaDataView<T>)));
    CUDA_CHECK(cudaMemcpy(d_views, h_views.data(), h_views.size() * sizeof(CudaDataView<T>), cudaMemcpyHostToDevice));

    int max_nodes = 1000000; int max_conn = 3000000;
    bool buffer_overflow = true;
    CudaExtractionResult<IDType> res;

    while (buffer_overflow) {
        res.max_nodes = max_nodes; res.max_conn = max_conn;
        CUDA_CHECK(cudaMalloc(&res.nodes, res.max_nodes * sizeof(FeatureElement)));
        CUDA_CHECK(cudaMemset(res.nodes, 0, res.max_nodes * sizeof(FeatureElement)));
        CUDA_CHECK(cudaMalloc(&res.node_count, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&res.edges, res.max_conn * sizeof(DeviceManifoldSimplex<IDType, 1>)));
        CUDA_CHECK(cudaMalloc(&res.faces, res.max_conn * sizeof(DeviceManifoldSimplex<IDType, 2>)));
        CUDA_CHECK(cudaMalloc(&res.volumes, res.max_conn * sizeof(DeviceManifoldSimplex<IDType, 3>)));
        CUDA_CHECK(cudaMalloc(&res.edge_count, sizeof(int))); CUDA_CHECK(cudaMalloc(&res.face_count, sizeof(int))); CUDA_CHECK(cudaMalloc(&res.volume_count, sizeof(int)));
        CUDA_CHECK(cudaMemset(res.node_count, 0, sizeof(int))); CUDA_CHECK(cudaMemset(res.edge_count, 0, sizeof(int))); CUDA_CHECK(cudaMemset(res.face_count, 0, sizeof(int))); CUDA_CHECK(cudaMemset(res.volume_count, 0, sizeof(int)));

        uint64_t n_hc = d_mesh.get_num_hypercubes();
        int n_types = get_num_simplex_types(d_mesh.ndims, PredicateType::Device::codimension);
        uint64_t total = n_hc * (uint64_t)n_types;
        extraction_kernel<<< (total+255)/256, 256 >>>(d_mesh, predicate_.get_device(), d_views, h_views.size(), res);
        CUDA_CHECK(cudaDeviceSynchronize());

        int h_n, h_e, h_f, h_v;
        CUDA_CHECK(cudaMemcpy(&h_n, res.node_count, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_e, res.edge_count, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_f, res.face_count, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_v, res.volume_count, sizeof(int), cudaMemcpyDeviceToHost));

        if (h_n > max_nodes || std::max({h_e, h_f, h_v}) > max_conn) {
            max_nodes = h_n + 1000; max_conn = std::max({h_e, h_f, h_v}) + 1000;
            CUDA_CHECK(cudaFree(res.nodes)); CUDA_CHECK(cudaFree(res.node_count));
            CUDA_CHECK(cudaFree(res.edges)); CUDA_CHECK(cudaFree(res.edge_count));
            CUDA_CHECK(cudaFree(res.faces)); CUDA_CHECK(cudaFree(res.face_count));
            CUDA_CHECK(cudaFree(res.volumes)); CUDA_CHECK(cudaFree(res.volume_count));
        } else { buffer_overflow = false; }
    }

    int h_node_count; CUDA_CHECK(cudaMemcpy(&h_node_count, res.node_count, sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<FeatureElement> h_elements(h_node_count);
    if (h_node_count > 0) CUDA_CHECK(cudaMemcpy(h_elements.data(), res.nodes, h_node_count * sizeof(FeatureElement), cudaMemcpyDeviceToHost));

    std::sort(h_elements.begin(), h_elements.end(), [](const FeatureElement& a, const FeatureElement& b) { return a.simplex < b.simplex; });
    for (const auto& el : h_elements) {
        if (active_nodes_.find(el.simplex) == active_nodes_.end()) {
            uint64_t node_id = uf_.add(); active_nodes_[el.simplex] = node_id;
            node_elements_[node_id] = el; node_id_to_simplex_[node_id] = el.simplex;
        }
    }

    for (int dim = 1; dim <= 3; ++dim) {
        int count = 0;
        if (dim == 1) { CUDA_CHECK(cudaMemcpy(&count, res.edge_count, sizeof(int), cudaMemcpyDeviceToHost)); if (count > 0) {
            std::vector<DeviceManifoldSimplex<IDType, 1>> h_s(count); CUDA_CHECK(cudaMemcpy(h_s.data(), res.edges, count*sizeof(h_s[0]), cudaMemcpyDeviceToHost));
            for (const auto& s : h_s) { std::vector<IDType> nodes; for(int i=0; i<=dim; ++i) { IDType nid; if(resolve_simplex_to_node_regular(s.nodes[i], reg_mesh, m, nid)) nodes.push_back(nid); }
            if(nodes.size()==dim+1) { std::sort(nodes.begin(), nodes.end()); manifold_simplices_[dim].push_back(nodes); } }
        }} else if (dim == 2) { CUDA_CHECK(cudaMemcpy(&count, res.face_count, sizeof(int), cudaMemcpyDeviceToHost)); if (count > 0) {
            std::vector<DeviceManifoldSimplex<IDType, 2>> h_s(count); CUDA_CHECK(cudaMemcpy(h_s.data(), res.faces, count*sizeof(h_s[0]), cudaMemcpyDeviceToHost));
            for (const auto& s : h_s) { std::vector<IDType> nodes; for(int i=0; i<=dim; ++i) { IDType nid; if(resolve_simplex_to_node_regular(s.nodes[i], reg_mesh, m, nid)) nodes.push_back(nid); }
            if(nodes.size()==dim+1) { std::sort(nodes.begin(), nodes.end()); manifold_simplices_[dim].push_back(nodes); } }
        }} else if (dim == 3) { CUDA_CHECK(cudaMemcpy(&count, res.volume_count, sizeof(int), cudaMemcpyDeviceToHost)); if (count > 0) {
            std::vector<DeviceManifoldSimplex<IDType, 3>> h_s(count); CUDA_CHECK(cudaMemcpy(h_s.data(), res.volumes, count*sizeof(h_s[0]), cudaMemcpyDeviceToHost));
            for (const auto& s : h_s) { std::vector<IDType> nodes; for(int i=0; i<=dim; ++i) { IDType nid; if(resolve_simplex_to_node_regular(s.nodes[i], reg_mesh, m, nid)) nodes.push_back(nid); }
            if(nodes.size()==dim+1) { std::sort(nodes.begin(), nodes.end()); manifold_simplices_[dim].push_back(nodes); } }
        }}
    }

    // device_arrays will automatically clean up device memory via ndarray's RAII
    CUDA_CHECK(cudaFree(d_views));
    CUDA_CHECK(cudaFree(res.nodes)); CUDA_CHECK(cudaFree(res.node_count));
    CUDA_CHECK(cudaFree(res.edges)); CUDA_CHECK(cudaFree(res.edge_count));
    CUDA_CHECK(cudaFree(res.faces)); CUDA_CHECK(cudaFree(res.face_count));
    CUDA_CHECK(cudaFree(res.volumes)); CUDA_CHECK(cudaFree(res.volume_count));
    auto t_end = std::chrono::high_resolution_clock::now();
    auto d_total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
    std::cout << "CUDA Execution Total=" << d_total_ms << "ms" << std::endl;
}

template <typename T, typename PredicateType, typename IDType>
void SimplicialEngine<T, PredicateType, IDType>::execute_cuda_unstructured(std::shared_ptr<UnstructuredSimplicialMesh> unst_mesh, const std::map<std::string, ftk::ndarray<T>>& data, const std::vector<std::string>& var_names) {
    auto t_start = std::chrono::high_resolution_clock::now();
    clear_results();

    UnstructuredSimplicialMeshDevice d_mesh;
    d_mesh.spatial_dim = unst_mesh->get_spatial_dimension();
    d_mesh.cell_dim = unst_mesh->get_total_dimension();
    
    for (int k = 0; k <= d_mesh.cell_dim; ++k) {
        std::atomic<uint64_t> n_s(0); unst_mesh->iterate_simplices(k, [&](const Simplex& s) { n_s++; });
        d_mesh.n_simplices[k] = n_s.load();
        std::vector<Simplex> h_simplices(d_mesh.n_simplices[k]);
        std::atomic<uint64_t> counter(0);
        unst_mesh->iterate_simplices(k, [&](const Simplex& s) { h_simplices[counter.fetch_add(1)] = s; });
        CUDA_CHECK(cudaMalloc((void**)&d_mesh.simplices[k], d_mesh.n_simplices[k] * sizeof(Simplex)));
        CUDA_CHECK(cudaMemcpy((void*)d_mesh.simplices[k], h_simplices.data(), d_mesh.n_simplices[k] * sizeof(Simplex), cudaMemcpyHostToDevice));
    }

    std::vector<std::string> vars = var_names;
    if (vars.empty()) {
        if constexpr (std::is_same_v<PredicateType, ContourPredicate<T>>) { vars = {predicate_.var_name}; }
        else if constexpr (std::is_same_v<PredicateType, CriticalPointPredicate<m, T>>) {
            for(int i=0; i<m; ++i) vars.push_back(predicate_.var_names[i]);
            if (!predicate_.scalar_var_name.empty()) vars.push_back(predicate_.scalar_var_name);
        } else if constexpr (std::is_same_v<PredicateType, FiberPredicate<T>>) {
            vars = {predicate_.var_names[0], predicate_.var_names[1]};
        } else if constexpr (std::is_same_v<PredicateType, TDGLVortexPredicate<T>>) {
            vars = {predicate_.re_name, predicate_.im_name};
        } else if constexpr (has_var_names_v<PredicateType>) {
            for(int i=0; i<m; ++i) vars.push_back(predicate_.var_names[i]);
        }
    }

    // Upload arrays to device using ndarray's built-in CUDA support
    std::vector<ftk::ndarray<T>> device_arrays;
    std::vector<CudaDataView<T>> h_views;

    for (const auto& name : vars) {
        ftk::ndarray<T> arr = data.at(name);
        arr.copy_to_device(ftk::NDARRAY_DEVICE_CUDA, 0);

        CudaDataView<T> view;
        view.data = static_cast<T*>(arr.get_devptr());
        view.ndims = 1; view.dims[0] = arr.nelem(); view.s[0] = 1;
        h_views.push_back(view);
        device_arrays.push_back(std::move(arr));
    }

    CudaDataView<T>* d_views;
    CUDA_CHECK(cudaMalloc(&d_views, h_views.size() * sizeof(CudaDataView<T>)));
    CUDA_CHECK(cudaMemcpy(d_views, h_views.data(), h_views.size() * sizeof(CudaDataView<T>), cudaMemcpyHostToDevice));

    int max_nodes = 1000000;
    CudaExtractionResult<IDType> res;
    CUDA_CHECK(cudaMalloc(&res.nodes, max_nodes * sizeof(FeatureElement)));
    CUDA_CHECK(cudaMalloc(&res.node_count, sizeof(int)));
    CUDA_CHECK(cudaMemset(res.node_count, 0, sizeof(int)));
    res.max_nodes = max_nodes;

    uint64_t n_total = std::max(d_mesh.n_simplices[m], d_mesh.n_simplices[d_mesh.cell_dim]);
    extraction_kernel_unstructured<<< (n_total+255)/256, 256 >>>(d_mesh, predicate_.get_device(), d_views, h_views.size(), res);
    CUDA_CHECK(cudaDeviceSynchronize());

    int h_n; CUDA_CHECK(cudaMemcpy(&h_n, res.node_count, sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<FeatureElement> h_elements(h_n);
    if (h_n > 0) CUDA_CHECK(cudaMemcpy(h_elements.data(), res.nodes, h_n * sizeof(FeatureElement), cudaMemcpyDeviceToHost));

    for (const auto& el : h_elements) {
        if (active_nodes_.find(el.simplex) == active_nodes_.end()) {
            uint64_t node_id = uf_.add(); active_nodes_[el.simplex] = node_id;
            node_elements_[node_id] = el; node_id_to_simplex_[node_id] = el.simplex;
        }
    }

    // device_arrays will automatically clean up device memory via ndarray's RAII
    CUDA_CHECK(cudaFree(d_views)); CUDA_CHECK(cudaFree(res.nodes)); CUDA_CHECK(cudaFree(res.node_count));
    for (int k = 0; k <= d_mesh.cell_dim; ++k) CUDA_CHECK(cudaFree((void*)d_mesh.simplices[k]));
    
    auto t_end = std::chrono::high_resolution_clock::now();
    std::cout << "CUDA Unstructured Total=" << std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count() << "ms" << std::endl;
}

template <typename T, typename PredicateType, typename IDType>
void SimplicialEngine<T, PredicateType, IDType>::execute_cuda_extruded(std::shared_ptr<ExtrudedSimplicialMesh> ext_mesh, const std::map<std::string, ftk::ndarray<T>>& data, const std::vector<std::string>& var_names) {
    auto t_start = std::chrono::high_resolution_clock::now();
    clear_results();

    auto unst_base = std::dynamic_pointer_cast<UnstructuredSimplicialMesh>(ext_mesh->get_base_mesh());
    if (!unst_base) { std::cerr << "CUDA Extruded requires Unstructured base mesh." << std::endl; return; }

    ExtrudedSimplicialMeshDevice d_mesh;
    d_mesh.n_layers = ext_mesh->get_n_layers();
    d_mesh.n_spatial_verts = ext_mesh->get_n_spatial_verts();
    d_mesh.base_mesh.spatial_dim = unst_base->get_spatial_dimension();
    d_mesh.base_mesh.cell_dim = unst_base->get_total_dimension();
    
    std::set<int> needed_dims = {0, m, m-1};
    for (int k : needed_dims) {
        if (k < 0 || k > d_mesh.base_mesh.cell_dim) continue;
        std::atomic<uint64_t> n_s(0); unst_base->iterate_simplices(k, [&](const Simplex& s) { n_s++; });
        d_mesh.base_mesh.n_simplices[k] = n_s.load();
        std::vector<Simplex> h_simplices(d_mesh.base_mesh.n_simplices[k]);
        std::atomic<uint64_t> counter(0);
        unst_base->iterate_simplices(k, [&](const Simplex& s) { h_simplices[counter.fetch_add(1)] = s; });
        CUDA_CHECK(cudaMalloc((void**)&d_mesh.base_mesh.simplices[k], d_mesh.base_mesh.n_simplices[k] * sizeof(Simplex)));
        CUDA_CHECK(cudaMemcpy((void*)d_mesh.base_mesh.simplices[k], h_simplices.data(), d_mesh.base_mesh.n_simplices[k] * sizeof(Simplex), cudaMemcpyHostToDevice));
    }

    std::vector<std::string> vars = var_names;
    if (vars.empty()) {
        if constexpr (std::is_same_v<PredicateType, ContourPredicate<T>>) { vars = {predicate_.var_name}; }
        else if constexpr (std::is_same_v<PredicateType, CriticalPointPredicate<m, T>>) {
            for(int i=0; i<m; ++i) vars.push_back(predicate_.var_names[i]);
            if (!predicate_.scalar_var_name.empty()) vars.push_back(predicate_.scalar_var_name);
        } else if constexpr (std::is_same_v<PredicateType, FiberPredicate<T>>) {
            vars = {predicate_.var_names[0], predicate_.var_names[1]};
        } else if constexpr (std::is_same_v<PredicateType, TDGLVortexPredicate<T>>) {
            vars = {predicate_.re_name, predicate_.im_name};
        } else if constexpr (has_var_names_v<PredicateType>) {
            for(int i=0; i<m; ++i) vars.push_back(predicate_.var_names[i]);
        }
    }

    // Upload arrays to device using ndarray's built-in CUDA support
    std::vector<ftk::ndarray<T>> device_arrays;
    std::vector<CudaDataView<T>> h_views;

    for (const auto& name : vars) {
        ftk::ndarray<T> arr = data.at(name);
        arr.copy_to_device(ftk::NDARRAY_DEVICE_CUDA, 0);

        CudaDataView<T> view;
        view.data = static_cast<T*>(arr.get_devptr());
        view.ndims = 1; view.dims[0] = arr.nelem(); view.s[0] = 1;
        h_views.push_back(view);
        device_arrays.push_back(std::move(arr));
    }

    CudaDataView<T>* d_views;
    CUDA_CHECK(cudaMalloc(&d_views, h_views.size() * sizeof(CudaDataView<T>)));
    CUDA_CHECK(cudaMemcpy(d_views, h_views.data(), h_views.size() * sizeof(CudaDataView<T>), cudaMemcpyHostToDevice));

    int max_nodes = 2000000;
    CudaExtractionResult<IDType> res;
    CUDA_CHECK(cudaMalloc(&res.nodes, max_nodes * sizeof(FeatureElement)));
    CUDA_CHECK(cudaMalloc(&res.node_count, sizeof(int)));
    CUDA_CHECK(cudaMemset(res.node_count, 0, sizeof(int)));
    res.max_nodes = max_nodes;

    uint64_t n_spatial_m = d_mesh.base_mesh.n_simplices[m];
    uint64_t n_spatial_m_minus_1 = (m > 0) ? d_mesh.base_mesh.n_simplices[m-1] : 0;
    uint64_t n_total = n_spatial_m * (d_mesh.n_layers + 1) + n_spatial_m_minus_1 * d_mesh.n_layers * m;

    extraction_kernel_extruded<<< (n_total+255)/256, 256 >>>(d_mesh, predicate_.get_device(), d_views, h_views.size(), res);
    CUDA_CHECK(cudaDeviceSynchronize());

    int h_n; CUDA_CHECK(cudaMemcpy(&h_n, res.node_count, sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<FeatureElement> h_elements(h_n);
    if (h_n > 0) CUDA_CHECK(cudaMemcpy(h_elements.data(), res.nodes, h_n * sizeof(FeatureElement), cudaMemcpyDeviceToHost));

    for (const auto& el : h_elements) {
        if (active_nodes_.find(el.simplex) == active_nodes_.end()) {
            uint64_t node_id = uf_.add(); active_nodes_[el.simplex] = node_id;
            node_elements_[node_id] = el; node_id_to_simplex_[node_id] = el.simplex;
        }
    }

    // device_arrays will automatically clean up device memory via ndarray's RAII
    CUDA_CHECK(cudaFree(d_views)); CUDA_CHECK(cudaFree(res.nodes)); CUDA_CHECK(cudaFree(res.node_count));
    for (int k : needed_dims) if (k >= 0 && k <= d_mesh.base_mesh.cell_dim) CUDA_CHECK(cudaFree((void*)d_mesh.base_mesh.simplices[k]));
    
    auto t_end = std::chrono::high_resolution_clock::now();
    std::cout << "CUDA Extruded Total=" << std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count() << "ms" << std::endl;
}

template <typename T, typename PredicateType, typename IDType>
void SimplicialEngine<T, PredicateType, IDType>::execute_cuda_streaming_regular(ftk::stream<ftk::native_storage>& stream,
                                   std::shared_ptr<RegularSimplicialMesh> spatial_mesh,
                                   const std::vector<std::string>& var_names) {
    auto t_start = std::chrono::high_resolution_clock::now();
    clear_results();

    int n_timesteps = stream.total_timesteps();
    std::cout << "CUDA Streaming: Processing " << n_timesteps << " timesteps (2 in memory)" << std::endl;

    // Determine variables to track
    std::vector<std::string> vars = var_names;
    if (vars.empty()) {
        if constexpr (std::is_same_v<PredicateType, ContourPredicate<T>>) {
            vars = {predicate_.var_name};
        } else if constexpr (std::is_same_v<PredicateType, CriticalPointPredicate<m, T>>) {
            if (predicate_.use_multicomponent && !predicate_.vector_var_name.empty()) {
                vars = {predicate_.vector_var_name};
            } else {
                for(int i=0; i<m; ++i) vars.push_back(predicate_.var_names[i]);
                if (!predicate_.scalar_var_name.empty()) vars.push_back(predicate_.scalar_var_name);
            }
        } else if constexpr (std::is_same_v<PredicateType, FiberPredicate<T>>) {
            vars = {predicate_.var_names[0], predicate_.var_names[1]};
        } else if constexpr (std::is_same_v<PredicateType, TDGLVortexPredicate<T>>) {
            vars = {predicate_.re_name, predicate_.im_name};
        }
    }

    // Get spatial dimensions from first timestep
    auto group_0 = stream.read(0);
    const auto& first_arr = group_0->template get_ref<T>(vars[0]);
    std::vector<uint64_t> spatial_dims;

    // Handle multi-component arrays: skip first dimension if it's component count
    int start_dim = 0;
    if (first_arr.nd() >= 2 && first_arr.dimf(0) >= 1 && first_arr.dimf(0) <= 16) {
        start_dim = 1;  // Skip component dimension
    }
    for (int d = start_dim; d < first_arr.nd(); ++d) {
        spatial_dims.push_back(first_arr.dimf(d));
    }

    // Allocate persistent device buffers for 2 timesteps (slab)
    // These buffers will be reused across all timestep pairs
    std::vector<ftk::ndarray<T>> device_buffer_t0, device_buffer_t1;
    std::vector<CudaDataView<T>> h_views_t0, h_views_t1;

    for (const auto& var : vars) {
        const auto& ref_arr = group_0->template get_ref<T>(var);

        // Allocate device buffers with spatial shape (no time dimension)
        ftk::ndarray<T> d_buf0, d_buf1;
        std::vector<size_t> shape;
        for (size_t d = 0; d < ref_arr.nd(); ++d) shape.push_back(ref_arr.dimf(d));
        d_buf0.reshapef(shape);
        d_buf1.reshapef(shape);

        // Allocate on device
        d_buf0.to_device(ftk::NDARRAY_DEVICE_CUDA, 0);
        d_buf1.to_device(ftk::NDARRAY_DEVICE_CUDA, 0);

        // Create views
        CudaDataView<T> view0, view1;
        view0.data = static_cast<T*>(d_buf0.get_devptr());
        view1.data = static_cast<T*>(d_buf1.get_devptr());

        auto lattice = ref_arr.get_lattice();
        for (int i = 0; i < 2; ++i) {
            auto& view = (i == 0) ? view0 : view1;
            view.ndims = ref_arr.nd();
            for(int j=0; j<4; ++j) {
                view.dims[j] = (j < ref_arr.nd()) ? ref_arr.dimf(j) : 1;
                view.s[j] = (j < ref_arr.nd()) ? lattice.prod_[ref_arr.nd() - 1 - j] : 0;
            }
        }

        device_buffer_t0.push_back(std::move(d_buf0));
        device_buffer_t1.push_back(std::move(d_buf1));
        h_views_t0.push_back(view0);
        h_views_t1.push_back(view1);
    }

    // Allocate slab views array (combines t0 and t1)
    std::vector<CudaDataView<T>> h_views_slab;
    for (size_t i = 0; i < vars.size(); ++i) {
        h_views_slab.push_back(h_views_t0[i]);
        h_views_slab.push_back(h_views_t1[i]);
    }

    CudaDataView<T>* d_views;
    CUDA_CHECK(cudaMalloc(&d_views, h_views_slab.size() * sizeof(CudaDataView<T>)));

    // Setup device mesh for slab (2 timesteps)
    RegularSimplicialMeshDevice d_mesh;
    d_mesh.ndims = spatial_dims.size() + 1;  // spatial + time
    std::vector<uint64_t> slab_dims = spatial_dims;
    slab_dims.push_back(2);  // 2 timesteps
    for(int i=0; i<4; ++i) {
        d_mesh.local_dims[i] = (i < d_mesh.ndims) ? slab_dims[i] : 1;
        d_mesh.offset[i] = 0;  // Will update per slab
        d_mesh.global_dims[i] = (i < d_mesh.ndims) ? (i == d_mesh.ndims - 1 ? n_timesteps : slab_dims[i]) : 1;
    }

    // Allocate extraction result buffers
    int max_nodes = 1000000, max_conn = 3000000;
    CudaExtractionResult<IDType> res;
    res.max_nodes = max_nodes; res.max_conn = max_conn;
    CUDA_CHECK(cudaMalloc(&res.nodes, res.max_nodes * sizeof(FeatureElement)));
    CUDA_CHECK(cudaMemset(res.nodes, 0, res.max_nodes * sizeof(FeatureElement)));
    CUDA_CHECK(cudaMalloc(&res.node_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&res.edges, res.max_conn * sizeof(DeviceManifoldSimplex<IDType, 1>)));
    CUDA_CHECK(cudaMalloc(&res.faces, res.max_conn * sizeof(DeviceManifoldSimplex<IDType, 2>)));
    CUDA_CHECK(cudaMalloc(&res.volumes, res.max_conn * sizeof(DeviceManifoldSimplex<IDType, 3>)));
    CUDA_CHECK(cudaMalloc(&res.edge_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&res.face_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&res.volume_count, sizeof(int)));

    // Stream through timestep pairs
    for (int t = 0; t < n_timesteps - 1; ++t) {
        auto t_slab_start = std::chrono::high_resolution_clock::now();

        // Read timestep pair from stream
        auto group_t0 = stream.read(t);
        auto group_t1 = stream.read(t + 1);

        // Upload data to device buffers (reusing allocated memory)
        for (size_t i = 0; i < vars.size(); ++i) {
            const auto& arr_t0 = group_t0->template get_ref<T>(vars[i]);
            const auto& arr_t1 = group_t1->template get_ref<T>(vars[i]);

            CUDA_CHECK(cudaMemcpy(device_buffer_t0[i].get_devptr(), arr_t0.pdata(),
                                 arr_t0.nelem() * sizeof(T), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(device_buffer_t1[i].get_devptr(), arr_t1.pdata(),
                                 arr_t1.nelem() * sizeof(T), cudaMemcpyHostToDevice));
        }

        // Update device views and mesh offset for current slab
        CUDA_CHECK(cudaMemcpy(d_views, h_views_slab.data(),
                             h_views_slab.size() * sizeof(CudaDataView<T>), cudaMemcpyHostToDevice));

        d_mesh.offset[d_mesh.ndims - 1] = t;  // Time offset

        // Reset result counters
        CUDA_CHECK(cudaMemset(res.node_count, 0, sizeof(int)));
        CUDA_CHECK(cudaMemset(res.edge_count, 0, sizeof(int)));
        CUDA_CHECK(cudaMemset(res.face_count, 0, sizeof(int)));
        CUDA_CHECK(cudaMemset(res.volume_count, 0, sizeof(int)));

        // Launch extraction kernel
        uint64_t n_hc = d_mesh.get_num_hypercubes();
        int n_types = get_num_simplex_types(d_mesh.ndims, PredicateType::Device::codimension);
        uint64_t total = n_hc * (uint64_t)n_types;
        extraction_kernel<<< (total+255)/256, 256 >>>(d_mesh, predicate_.get_device(), d_views, vars.size(), res);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Copy results back to host
        int h_node_count;
        CUDA_CHECK(cudaMemcpy(&h_node_count, res.node_count, sizeof(int), cudaMemcpyDeviceToHost));

        if (h_node_count > 0) {
            std::vector<FeatureElement> h_elements(h_node_count);
            CUDA_CHECK(cudaMemcpy(h_elements.data(), res.nodes,
                                 h_node_count * sizeof(FeatureElement), cudaMemcpyDeviceToHost));

            // Insert into tracking structure
            std::sort(h_elements.begin(), h_elements.end(),
                     [](const FeatureElement& a, const FeatureElement& b) { return a.simplex < b.simplex; });

            for (const auto& el : h_elements) {
                if (active_nodes_.find(el.simplex) == active_nodes_.end()) {
                    uint64_t node_id = uf_.add();
                    active_nodes_[el.simplex] = node_id;
                    node_elements_[node_id] = el;
                    node_id_to_simplex_[node_id] = el.simplex;
                }
            }
        }

        // Process manifold connectivity
        int h_e, h_f, h_v;
        CUDA_CHECK(cudaMemcpy(&h_e, res.edge_count, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_f, res.face_count, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_v, res.volume_count, sizeof(int), cudaMemcpyDeviceToHost));

        if (h_e > 0) {
            std::vector<DeviceManifoldSimplex<IDType, 1>> h_s(h_e);
            CUDA_CHECK(cudaMemcpy(h_s.data(), res.edges, h_e * sizeof(h_s[0]), cudaMemcpyDeviceToHost));
            for (const auto& s : h_s) {
                std::vector<IDType> nodes;
                for(int i=0; i<=1; ++i) {
                    IDType nid;
                    if(resolve_simplex_to_node_regular(s.nodes[i], spatial_mesh, m, nid))
                        nodes.push_back(nid);
                }
                if(nodes.size()==2) {
                    std::sort(nodes.begin(), nodes.end());
                    manifold_simplices_[1].push_back(nodes);
                }
            }
        }

        auto t_slab_end = std::chrono::high_resolution_clock::now();
        auto slab_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_slab_end - t_slab_start).count();
        std::cout << "  Slab [" << t << ", " << (t+1) << "]: " << h_node_count << " features, "
                  << slab_ms << "ms" << std::endl;
    }

    // Cleanup
    CUDA_CHECK(cudaFree(d_views));
    CUDA_CHECK(cudaFree(res.nodes)); CUDA_CHECK(cudaFree(res.node_count));
    CUDA_CHECK(cudaFree(res.edges)); CUDA_CHECK(cudaFree(res.edge_count));
    CUDA_CHECK(cudaFree(res.faces)); CUDA_CHECK(cudaFree(res.face_count));
    CUDA_CHECK(cudaFree(res.volumes)); CUDA_CHECK(cudaFree(res.volume_count));
    // device_buffer_t0 and device_buffer_t1 cleaned up automatically via RAII

    auto t_end = std::chrono::high_resolution_clock::now();
    auto d_total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count();
    std::cout << "CUDA Streaming Total=" << d_total_ms << "ms (memory: 2 timesteps)" << std::endl;
}

} // namespace ftk2
#endif
