#include "align_harness.h"
#include "GIPC.cuh"
#include "ACCD.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include <fstream>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#define MKDIR(d) _mkdir(d)
#else
#define MKDIR(d) mkdir(d, 0755)
#endif

// ============================================================================
// Minimal .npy reader/writer (NumPy format v1.0)
// ============================================================================

static void npy_write(const char* path, const char* descr,
                      const std::vector<int>& shape,
                      const void* data, size_t elem_size)
{
    std::string header = "{'descr': '";
    header += descr;
    header += "', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); i++) {
        header += std::to_string(shape[i]);
        header += ",";
        if (i + 1 < shape.size()) header += " ";
    }
    header += "), }";

    // pad header to multiple of 64 bytes (including magic+version+header_len)
    size_t prefix_len = 10; // magic(6) + version(2) + header_len(2)
    size_t pad = 64 - ((prefix_len + header.size() + 1) % 64);
    if (pad == 64) pad = 0;
    header.append(pad, ' ');
    header += '\n';

    uint16_t header_len = static_cast<uint16_t>(header.size());

    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "npy_write: cannot open %s\n", path); return; }

    // magic
    const char magic[] = "\x93NUMPY";
    fwrite(magic, 1, 6, f);
    // version 1.0
    uint8_t ver[2] = {1, 0};
    fwrite(ver, 1, 2, f);
    fwrite(&header_len, 2, 1, f);
    fwrite(header.data(), 1, header.size(), f);

    size_t n_elems = 1;
    for (auto s : shape) n_elems *= s;
    if (n_elems > 0 && data)
        fwrite(data, elem_size, n_elems, f);
    fclose(f);
}

static void npy_write_float64(const char* path,
                               const std::vector<int>& shape,
                               const double* data)
{
    npy_write(path, "<f8", shape, data, sizeof(double));
}

static void npy_write_int32(const char* path,
                             const std::vector<int>& shape,
                             const int32_t* data)
{
    npy_write(path, "<i4", shape, data, sizeof(int32_t));
}

static void npy_write_uint32(const char* path,
                              const std::vector<int>& shape,
                              const uint32_t* data)
{
    npy_write(path, "<u4", shape, data, sizeof(uint32_t));
}

struct NpyArray {
    std::vector<char> data;
    std::vector<int> shape;
    std::string descr;
    size_t elem_size = 0;

    size_t n_elems() const {
        size_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }
};

static NpyArray npy_read(const char* path)
{
    NpyArray arr;
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "npy_read: cannot open %s\n", path); return arr; }

    char magic[6];
    fread(magic, 1, 6, f);

    uint8_t ver[2];
    fread(ver, 1, 2, f);

    uint16_t header_len;
    fread(&header_len, 2, 1, f);

    std::string header(header_len, '\0');
    fread(&header[0], 1, header_len, f);

    // parse descr
    auto pos = header.find("'descr'");
    if (pos != std::string::npos) {
        auto q1 = header.find("'", pos + 8);
        auto q2 = header.find("'", q1 + 1);
        arr.descr = header.substr(q1 + 1, q2 - q1 - 1);
    }

    if (arr.descr == "<f8" || arr.descr == "float64") arr.elem_size = 8;
    else if (arr.descr == "<i4" || arr.descr == "int32") arr.elem_size = 4;
    else if (arr.descr == "<u4" || arr.descr == "uint32") arr.elem_size = 4;
    else {
        fprintf(stderr, "npy_read: unsupported descr '%s' in %s\n", arr.descr.c_str(), path);
        fclose(f);
        return arr;
    }

    // parse shape
    pos = header.find("'shape'");
    if (pos != std::string::npos) {
        auto p1 = header.find("(", pos);
        auto p2 = header.find(")", p1);
        std::string shape_str = header.substr(p1 + 1, p2 - p1 - 1);
        // parse comma-separated ints
        size_t sp = 0;
        while (sp < shape_str.size()) {
            while (sp < shape_str.size() && (shape_str[sp] == ' ' || shape_str[sp] == ',')) sp++;
            if (sp >= shape_str.size()) break;
            int val = atoi(shape_str.c_str() + sp);
            arr.shape.push_back(val);
            while (sp < shape_str.size() && shape_str[sp] != ',' && shape_str[sp] != ')') sp++;
        }
    }

    size_t n = arr.n_elems();
    arr.data.resize(n * arr.elem_size);
    fread(arr.data.data(), arr.elem_size, n, f);
    fclose(f);
    return arr;
}

// ============================================================================
// Config parsing
// ============================================================================

struct AlignConfig {
    double d_hat = 2.807e-3;
    double kappa = 1e8;
    int export_frame = -1;
    int export_newton = -1;
};

static AlignConfig load_align_config(const std::string& workspace)
{
    AlignConfig cfg;
    std::string path = workspace + "/align_config.json";
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        fprintf(stderr, "Cannot open %s\n", path.c_str());
        return cfg;
    }
    nlohmann::json j;
    ifs >> j;
    if (j.contains("d_hat")) cfg.d_hat = j["d_hat"].get<double>();
    if (j.contains("kappa")) cfg.kappa = j["kappa"].get<double>();
    if (j.contains("export_frame")) cfg.export_frame = j["export_frame"].get<int>();
    if (j.contains("export_newton")) cfg.export_newton = j["export_newton"].get<int>();
    printf("[ALIGN] config: d_hat=%.6e kappa=%.6e export_frame=%d export_newton=%d\n",
           cfg.d_hat, cfg.kappa, cfg.export_frame, cfg.export_newton);
    return cfg;
}

// ============================================================================
// CLI helpers
// ============================================================================

static const char* get_arg(int argc, char** argv, const char* name)
{
    for (int i = 1; i < argc - 1; i++) {
        if (strcmp(argv[i], name) == 0) return argv[i + 1];
    }
    return nullptr;
}

static bool has_arg(int argc, char** argv, const char* name)
{
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], name) == 0) return true;
    }
    return false;
}

static void ensure_dir(const std::string& dir)
{
    MKDIR(dir.c_str());
}

// ============================================================================
// Per-pair energy kernel (calls existing __cal_Barrier_energy device function)
// ============================================================================

extern __device__ double __cal_Barrier_energy(const double3* _vertexes,
                                              const double3* _rest_vertexes,
                                              int4           MMCVIDI,
                                              double         _Kappa,
                                              double         _dHat);

__global__ void _calBarrierEnergyPerPair(const double3* _vertexes,
                                         const double3* _rest_vertexes,
                                         const int4*    _collisionPairs,
                                         double*        out_energy,
                                         double         dHat,
                                         double         Kappa,
                                         int            number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= number) return;
    out_energy[idx] = __cal_Barrier_energy(_vertexes, _rest_vertexes,
                                           _collisionPairs[idx], Kappa, dHat);
}

// ============================================================================
// Per-pair CCD TOI kernel (based on _reduct_min_selfTimeStep_to_double)
// ============================================================================

__global__ void _calCCDTOIPerPair(const double3* vertexes,
                                   const int4*    ccd_pairs,
                                   const double3* moveDir,
                                   double*        out_toi,
                                   double         slackness,
                                   int            number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= number) return;

    double CCDDistRatio = 1.0 - slackness;
    int4 MMCVIDI = ccd_pairs[idx];

    if (MMCVIDI.x < 0) {
        int v0 = -MMCVIDI.x - 1;
        out_toi[idx] = point_triangle_ccd(
            vertexes[v0], vertexes[MMCVIDI.y],
            vertexes[MMCVIDI.z], vertexes[MMCVIDI.w],
            __GEIGEN__::__s_vec_multiply(moveDir[v0], -1),
            __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.y], -1),
            __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.z], -1),
            __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.w], -1),
            CCDDistRatio, 0);
    } else {
        out_toi[idx] = edge_edge_ccd(
            vertexes[MMCVIDI.x], vertexes[MMCVIDI.y],
            vertexes[MMCVIDI.z], vertexes[MMCVIDI.w],
            __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.x], -1),
            __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.y], -1),
            __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.z], -1),
            __GEIGEN__::__s_vec_multiply(moveDir[MMCVIDI.w], -1),
            CCDDistRatio, 0);
    }
}

// ============================================================================
// DCD Harness
// ============================================================================

int run_dcd_harness(int argc, char** argv)
{
    const char* workspace = get_arg(argc, argv, "--workspace");
    if (!workspace) {
        fprintf(stderr, "Usage: gipc --DCD --workspace <dir>\n");
        return 1;
    }
    std::string ws(workspace);
    AlignConfig cfg = load_align_config(ws);
    std::string out_dir = ws + "/GIPC";
    ensure_dir(out_dir);

    auto verts_npy      = npy_read((ws + "/verts.npy").c_str());
    auto rest_verts_npy = npy_read((ws + "/rest_verts.npy").c_str());
    auto surf_verts_npy = npy_read((ws + "/surf_verts.npy").c_str());
    auto surf_edges_npy = npy_read((ws + "/surf_edges.npy").c_str());
    auto surf_faces_npy = npy_read((ws + "/surf_faces.npy").c_str());
    auto body_id_npy    = npy_read((ws + "/body_id.npy").c_str());

    if (verts_npy.data.empty() || surf_verts_npy.data.empty() ||
        surf_edges_npy.data.empty() || surf_faces_npy.data.empty()) {
        fprintf(stderr, "[DCD] Missing input files in workspace\n");
        return 1;
    }

    int n_verts      = verts_npy.shape[0];
    int n_surf_verts = surf_verts_npy.shape[0];
    int n_edges      = surf_edges_npy.shape[0];
    int n_faces      = surf_faces_npy.shape[0];

    printf("[DCD] n_verts=%d n_surf_verts=%d n_edges=%d n_faces=%d\n",
           n_verts, n_surf_verts, n_edges, n_faces);

    double*   h_verts      = (double*)verts_npy.data.data();
    double*   h_rest_verts = (double*)rest_verts_npy.data.data();
    int32_t*  h_surf_verts = (int32_t*)surf_verts_npy.data.data();
    int32_t*  h_surf_edges = (int32_t*)surf_edges_npy.data.data();
    int32_t*  h_surf_faces = (int32_t*)surf_faces_npy.data.data();
    int32_t*  h_body_id    = body_id_npy.data.empty() ? nullptr : (int32_t*)body_id_npy.data.data();

    GIPC ipc;
    ipc.vertexNum      = n_verts;
    ipc.surf_vertexNum = n_surf_verts;
    ipc.edge_Num       = n_edges;
    ipc.surface_Num    = n_faces;
    ipc.tetrahedraNum  = 0;
    ipc.dHat           = cfg.d_hat * cfg.d_hat;
    ipc.MAX_COLLITION_PAIRS_NUM     = n_surf_verts * 16;
    ipc.MAX_CCD_COLLITION_PAIRS_NUM = n_surf_verts * 16;
    ipc.pcg_data.P_type = 0;

    CUDA_SAFE_CALL(cudaMalloc((void**)&ipc._vertexes, n_verts * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&ipc._rest_vertexes, n_verts * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&ipc._moveDir, n_verts * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMemcpy(ipc._vertexes, h_verts,
                              n_verts * sizeof(double3), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(ipc._rest_vertexes, h_rest_verts,
                              n_verts * sizeof(double3), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemset(ipc._moveDir, 0, n_verts * sizeof(double3)));

    ipc.MALLOC_DEVICE_MEM();

    CUDA_SAFE_CALL(cudaMemcpy(ipc._faces, h_surf_faces,
                              n_faces * sizeof(uint3), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(ipc._edges, h_surf_edges,
                              n_edges * sizeof(uint2), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(ipc._surfVerts, h_surf_verts,
                              n_surf_verts * sizeof(uint32_t), cudaMemcpyHostToDevice));

    int* d_btype = nullptr;
    int* d_bodyId = nullptr;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_btype, n_verts * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_bodyId, n_verts * sizeof(int)));
    CUDA_SAFE_CALL(cudaMemset(d_btype, 0, n_verts * sizeof(int)));
    if (h_body_id) {
        CUDA_SAFE_CALL(cudaMemcpy(d_bodyId, h_body_id,
                                  n_verts * sizeof(int), cudaMemcpyHostToDevice));
    } else {
        CUDA_SAFE_CALL(cudaMemset(d_bodyId, 0, n_verts * sizeof(int)));
    }

    ipc.initBVH(d_btype, d_bodyId);
    ipc.buildBVH();

    CUDA_SAFE_CALL(cudaMemset(ipc._cpNum, 0, 5 * sizeof(uint32_t)));
    CUDA_SAFE_CALL(cudaMemset(ipc._gpNum, 0, sizeof(uint32_t)));
    ipc.bvh_f.SelfCollitionDetect(ipc.dHat);
    ipc.bvh_e.SelfCollitionDetect(ipc.dHat);
    CUDA_SAFE_CALL(cudaMemcpy(&ipc.h_cpNum, ipc._cpNum, 5 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    ipc.h_gpNum = 0;

    int n_pairs = ipc.h_cpNum[0];
    printf("[DCD] Active contact pairs: %d (PP=%d PE=%d PT+EE=%d)\n",
           n_pairs, ipc.h_cpNum[2], ipc.h_cpNum[3], ipc.h_cpNum[4]);

    if (n_pairs == 0) {
        printf("[DCD] No active pairs, writing empty outputs\n");
        int32_t dummy_i = 0;
        npy_write_int32((out_dir + "/gipc_dcd_pairs.npy").c_str(), {0, 4}, &dummy_i);
        double dummy_d = 0;
        npy_write_float64((out_dir + "/gipc_dcd_energy.npy").c_str(), {0}, &dummy_d);
        std::vector<double> zero_grad(n_verts * 3, 0.0);
        npy_write_float64((out_dir + "/gipc_dcd_grad.npy").c_str(), {n_verts, 3}, zero_grad.data());
    } else {
        // 1. Download collision pairs
        std::vector<int4> h_pairs(n_pairs);
        CUDA_SAFE_CALL(cudaMemcpy(h_pairs.data(), ipc._collisonPairs,
                                  n_pairs * sizeof(int4), cudaMemcpyDeviceToHost));

        npy_write_int32((out_dir + "/gipc_dcd_pairs.npy").c_str(),
                        {n_pairs, 4}, (int32_t*)h_pairs.data());

        // 2. Per-pair energy
        double* d_energy;
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_energy, n_pairs * sizeof(double)));
        {
            int blockNum = (n_pairs + 255) / 256;
            _calBarrierEnergyPerPair<<<blockNum, 256>>>(
                ipc._vertexes, ipc._rest_vertexes, ipc._collisonPairs,
                d_energy, ipc.dHat, cfg.kappa, n_pairs);
        }
        std::vector<double> h_energy(n_pairs);
        CUDA_SAFE_CALL(cudaMemcpy(h_energy.data(), d_energy,
                                  n_pairs * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaFree(d_energy));

        npy_write_float64((out_dir + "/gipc_dcd_energy.npy").c_str(),
                          {n_pairs}, h_energy.data());

        // 3. Per-vertex accumulated gradient (via existing kernel)
        double3* d_gradient;
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_gradient, n_verts * sizeof(double3)));
        CUDA_SAFE_CALL(cudaMemset(d_gradient, 0, n_verts * sizeof(double3)));
        ipc.calBarrierGradient(d_gradient, cfg.kappa);

        std::vector<double3> h_gradient(n_verts);
        CUDA_SAFE_CALL(cudaMemcpy(h_gradient.data(), d_gradient,
                                  n_verts * sizeof(double3), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaFree(d_gradient));

        npy_write_float64((out_dir + "/gipc_dcd_grad.npy").c_str(),
                          {n_verts, 3}, (double*)h_gradient.data());
    }

    printf("[DCD] Output written to %s/\n", out_dir.c_str());

    // Cleanup
    CUDA_SAFE_CALL(cudaFree(d_btype));
    CUDA_SAFE_CALL(cudaFree(d_bodyId));
    CUDA_SAFE_CALL(cudaFree(ipc._vertexes));
    CUDA_SAFE_CALL(cudaFree(ipc._rest_vertexes));
    CUDA_SAFE_CALL(cudaFree(ipc._moveDir));
    ipc._vertexes = nullptr;
    ipc._rest_vertexes = nullptr;
    ipc._moveDir = nullptr;

    return 0;
}

// ============================================================================
// CCD Harness
// ============================================================================

int run_ccd_harness(int argc, char** argv)
{
    const char* workspace = get_arg(argc, argv, "--workspace");
    if (!workspace) {
        fprintf(stderr, "Usage: gipc --CCD --workspace <dir>\n");
        return 1;
    }
    std::string ws(workspace);
    AlignConfig cfg = load_align_config(ws);
    std::string out_dir = ws + "/GIPC";
    ensure_dir(out_dir);

    // Load input .npy files
    auto verts_npy      = npy_read((ws + "/verts.npy").c_str());
    auto rest_verts_npy = npy_read((ws + "/rest_verts.npy").c_str());
    auto surf_verts_npy = npy_read((ws + "/surf_verts.npy").c_str());
    auto surf_edges_npy = npy_read((ws + "/surf_edges.npy").c_str());
    auto surf_faces_npy = npy_read((ws + "/surf_faces.npy").c_str());
    auto body_id_npy    = npy_read((ws + "/body_id.npy").c_str());
    auto dx_npy         = npy_read((ws + "/dx.npy").c_str());

    if (verts_npy.data.empty() || dx_npy.data.empty()) {
        fprintf(stderr, "[CCD] Missing input files (need verts.npy + dx.npy)\n");
        return 1;
    }

    int n_verts      = verts_npy.shape[0];
    int n_surf_verts = surf_verts_npy.shape[0];
    int n_edges      = surf_edges_npy.shape[0];
    int n_faces      = surf_faces_npy.shape[0];

    printf("[CCD] n_verts=%d n_surf_verts=%d n_edges=%d n_faces=%d\n",
           n_verts, n_surf_verts, n_edges, n_faces);

    double*   h_verts      = (double*)verts_npy.data.data();
    double*   h_rest_verts = (double*)rest_verts_npy.data.data();
    double*   h_dx         = (double*)dx_npy.data.data();
    int32_t*  h_surf_verts = (int32_t*)surf_verts_npy.data.data();
    int32_t*  h_surf_edges = (int32_t*)surf_edges_npy.data.data();
    int32_t*  h_surf_faces = (int32_t*)surf_faces_npy.data.data();
    int32_t*  h_body_id    = body_id_npy.data.empty() ? nullptr : (int32_t*)body_id_npy.data.data();

    // Negate dx to get GIPC moveDir convention
    std::vector<double> h_moveDir(n_verts * 3);
    for (int i = 0; i < n_verts * 3; i++) {
        h_moveDir[i] = -h_dx[i];
    }

    // Set up GIPC state
    GIPC ipc;
    ipc.vertexNum      = n_verts;
    ipc.surf_vertexNum = n_surf_verts;
    ipc.edge_Num       = n_edges;
    ipc.surface_Num    = n_faces;
    ipc.tetrahedraNum  = 0;
    ipc.dHat           = cfg.d_hat * cfg.d_hat;
    ipc.MAX_COLLITION_PAIRS_NUM     = n_surf_verts * 16;
    ipc.MAX_CCD_COLLITION_PAIRS_NUM = n_surf_verts * 16;

    // Disable MAS preconditioner (not needed for harness, prevents crash on cleanup)
    ipc.pcg_data.P_type = 0;

    // Allocate GPU memory
    CUDA_SAFE_CALL(cudaMalloc((void**)&ipc._vertexes, n_verts * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&ipc._rest_vertexes, n_verts * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&ipc._moveDir, n_verts * sizeof(double3)));

    CUDA_SAFE_CALL(cudaMemcpy(ipc._vertexes, h_verts,
                              n_verts * sizeof(double3), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(ipc._rest_vertexes, h_rest_verts,
                              n_verts * sizeof(double3), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(ipc._moveDir, h_moveDir.data(),
                              n_verts * sizeof(double3), cudaMemcpyHostToDevice));

    ipc.MALLOC_DEVICE_MEM();

    // Upload topology
    CUDA_SAFE_CALL(cudaMemcpy(ipc._faces, h_surf_faces,
                              n_faces * sizeof(uint3), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(ipc._edges, h_surf_edges,
                              n_edges * sizeof(uint2), cudaMemcpyHostToDevice));
    CUDA_SAFE_CALL(cudaMemcpy(ipc._surfVerts, h_surf_verts,
                              n_surf_verts * sizeof(uint32_t), cudaMemcpyHostToDevice));

    int* d_btype;
    int* d_bodyId;
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_btype, n_verts * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&d_bodyId, n_verts * sizeof(int)));
    CUDA_SAFE_CALL(cudaMemset(d_btype, 0, n_verts * sizeof(int)));
    if (h_body_id) {
        CUDA_SAFE_CALL(cudaMemcpy(d_bodyId, h_body_id,
                                  n_verts * sizeof(int), cudaMemcpyHostToDevice));
    } else {
        CUDA_SAFE_CALL(cudaMemset(d_bodyId, 0, n_verts * sizeof(int)));
    }

    ipc.initBVH(d_btype, d_bodyId);

    // Build swept BVH for CCD
    double alpha = 1.0;
    ipc.buildBVH_FULLCCD(alpha);
    ipc.buildFullCP(alpha);

    int n_ccd_pairs = ipc.h_ccd_cpNum;
    printf("[CCD] CCD pairs found: %d\n", n_ccd_pairs);

    if (n_ccd_pairs == 0) {
        printf("[CCD] No CCD pairs, writing empty outputs\n");
        npy_write_int32((out_dir + "/gipc_ccd_pairs.npy").c_str(), {0, 4}, nullptr);
        npy_write_float64((out_dir + "/gipc_ccd_toi.npy").c_str(), {0}, nullptr);
        double one = 1.0;
        npy_write_float64((out_dir + "/gipc_ccd_alpha.npy").c_str(), {1}, &one);
    } else {
        // Download CCD pairs
        std::vector<int4> h_ccd_pairs(n_ccd_pairs);
        CUDA_SAFE_CALL(cudaMemcpy(h_ccd_pairs.data(), ipc._ccd_collisonPairs,
                                  n_ccd_pairs * sizeof(int4), cudaMemcpyDeviceToHost));
        npy_write_int32((out_dir + "/gipc_ccd_pairs.npy").c_str(),
                        {n_ccd_pairs, 4}, (int32_t*)h_ccd_pairs.data());

        // Per-pair TOI
        double* d_toi;
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_toi, n_ccd_pairs * sizeof(double)));
        double slackness = 0.8;
        {
            int blockNum = (n_ccd_pairs + 255) / 256;
            _calCCDTOIPerPair<<<blockNum, 256>>>(
                ipc._vertexes, ipc._ccd_collisonPairs, ipc._moveDir,
                d_toi, slackness, n_ccd_pairs);
        }
        std::vector<double> h_toi(n_ccd_pairs);
        CUDA_SAFE_CALL(cudaMemcpy(h_toi.data(), d_toi,
                                  n_ccd_pairs * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_SAFE_CALL(cudaFree(d_toi));

        npy_write_float64((out_dir + "/gipc_ccd_toi.npy").c_str(),
                          {n_ccd_pairs}, h_toi.data());

        // Global alpha = min(TOI) * slackness (already in TOI from ACCD with slackness)
        // Actually ACCD returns the clamped step directly, so alpha = min(toi)
        double min_toi = h_toi[0];
        for (int i = 1; i < n_ccd_pairs; i++) {
            if (h_toi[i] < min_toi) min_toi = h_toi[i];
        }
        printf("[CCD] Global alpha (min TOI): %.15e\n", min_toi);
        npy_write_float64((out_dir + "/gipc_ccd_alpha.npy").c_str(), {1}, &min_toi);
    }

    printf("[CCD] Output written to %s/\n", out_dir.c_str());

    CUDA_SAFE_CALL(cudaFree(d_btype));
    CUDA_SAFE_CALL(cudaFree(d_bodyId));
    CUDA_SAFE_CALL(cudaFree(ipc._vertexes));
    CUDA_SAFE_CALL(cudaFree(ipc._rest_vertexes));
    CUDA_SAFE_CALL(cudaFree(ipc._moveDir));
    ipc._vertexes = nullptr;
    ipc._rest_vertexes = nullptr;
    ipc._moveDir = nullptr;

    return 0;
}

// ============================================================================
// Auto-export: dump surface data as .npy during normal GIPC run
// ============================================================================

void align_export_surface_data(const char* workspace_dir,
                               const double3* d_vertexes,
                               const double3* d_rest_vertexes,
                               const uint3*   d_faces,
                               const uint2*   d_edges,
                               const uint32_t* d_surfVerts,
                               const int*      d_bodyId,
                               const double3*  d_moveDir,
                               int vertexNum,
                               int surfaceNum,
                               int edgeNum,
                               int surfVertNum)
{
    std::string ws(workspace_dir);
    printf("[ALIGN-EXPORT] Dumping surface data to %s\n", workspace_dir);

    // verts.npy
    std::vector<double3> h_verts(vertexNum);
    CUDA_SAFE_CALL(cudaMemcpy(h_verts.data(), d_vertexes,
                              vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
    npy_write_float64((ws + "/verts.npy").c_str(),
                      {vertexNum, 3}, (double*)h_verts.data());

    // rest_verts.npy
    std::vector<double3> h_rest(vertexNum);
    CUDA_SAFE_CALL(cudaMemcpy(h_rest.data(), d_rest_vertexes,
                              vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
    npy_write_float64((ws + "/rest_verts.npy").c_str(),
                      {vertexNum, 3}, (double*)h_rest.data());

    // surf_faces.npy
    std::vector<uint3> h_faces(surfaceNum);
    CUDA_SAFE_CALL(cudaMemcpy(h_faces.data(), d_faces,
                              surfaceNum * sizeof(uint3), cudaMemcpyDeviceToHost));
    npy_write_int32((ws + "/surf_faces.npy").c_str(),
                    {surfaceNum, 3}, (int32_t*)h_faces.data());

    // surf_edges.npy
    std::vector<uint2> h_edges(edgeNum);
    CUDA_SAFE_CALL(cudaMemcpy(h_edges.data(), d_edges,
                              edgeNum * sizeof(uint2), cudaMemcpyDeviceToHost));
    npy_write_int32((ws + "/surf_edges.npy").c_str(),
                    {edgeNum, 2}, (int32_t*)h_edges.data());

    // surf_verts.npy
    std::vector<uint32_t> h_sv(surfVertNum);
    CUDA_SAFE_CALL(cudaMemcpy(h_sv.data(), d_surfVerts,
                              surfVertNum * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    npy_write_uint32((ws + "/surf_verts.npy").c_str(),
                     {surfVertNum}, h_sv.data());

    // body_id.npy
    std::vector<int> h_bid(vertexNum);
    CUDA_SAFE_CALL(cudaMemcpy(h_bid.data(), d_bodyId,
                              vertexNum * sizeof(int), cudaMemcpyDeviceToHost));
    npy_write_int32((ws + "/body_id.npy").c_str(),
                    {vertexNum}, (int32_t*)h_bid.data());

    // dx.npy = negated moveDir
    if (d_moveDir) {
        std::vector<double3> h_md(vertexNum);
        CUDA_SAFE_CALL(cudaMemcpy(h_md.data(), d_moveDir,
                                  vertexNum * sizeof(double3), cudaMemcpyDeviceToHost));
        std::vector<double> h_dx(vertexNum * 3);
        for (int i = 0; i < vertexNum; i++) {
            h_dx[i * 3 + 0] = -h_md[i].x;
            h_dx[i * 3 + 1] = -h_md[i].y;
            h_dx[i * 3 + 2] = -h_md[i].z;
        }
        npy_write_float64((ws + "/dx.npy").c_str(),
                          {vertexNum, 3}, h_dx.data());
    }

    printf("[ALIGN-EXPORT] Done\n");
}
