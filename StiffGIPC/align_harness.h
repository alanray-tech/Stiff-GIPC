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
