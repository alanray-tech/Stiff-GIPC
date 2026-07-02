#pragma once

int run_dcd_harness(int argc, char** argv);
int run_ccd_harness(int argc, char** argv);

// Auto-export: called from normal GIPC simulation mode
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
                               int surfVertNum);

// ============================================================================
// MAS preconditioner data export (zero algorithm changes)
// ============================================================================

class MASPreconditioner;

/// Export MAS init-time data (partition + neighbor CSR + hierarchy).
/// Call once after initPreconditioner_Matrix().
void align_export_mas_init(const char*             workspace_dir,
                           const MASPreconditioner& mp,
                           const int*              d_part_to_real,
                           const int*              d_real_to_part,
                           int                     n_fem_verts,
                           int                     part_map_size);

/// Export MAS per-Newton data (BCOO input + cluster matrices + hierarchy).
/// Call after setPreconditioner_bcoo().
/// d_bcoo_val is Eigen::Matrix3d* (9 doubles row-major per block), passed as void* to avoid Eigen in header.
void align_export_mas_newton(const char*             workspace_dir,
                             int                     frame,
                             int                     newton,
                             const MASPreconditioner& mp,
                             const void*             d_bcoo_val,
                             const int*              d_bcoo_row,
                             const int*              d_bcoo_col,
                             int                     bcoo_nnz,
                             int                     dof_offset);

/// Export MAS per-apply data (residual R input + output Z).
/// Call after preconditioning().
void align_export_mas_apply(const char*    workspace_dir,
                            int            frame,
                            int            newton,
                            int            pcg,
                            const double3* d_R,
                            const double3* d_Z,
                            int            n_fem_verts);
