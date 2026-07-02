#include <linear_system/preconditioner/fem_mas_preconditioner.h>
#include <linear_system/subsystem/fem_linear_subsystem.h>
#include <gipc/utils/timer.h>
#include "../../align_harness.h"

extern int step;  // frame counter from gl_main.cu (global scope)

namespace gipc
{

static int s_mas_last_frame = -1;
static int s_mas_newton = 0;
static int s_mas_pcg = 0;

MAS_Preconditioner::MAS_Preconditioner(FEMLinearSubsystem& subsystem,
                                       MASPreconditioner&  mMAS,
                                       double*             mMasses,
                                       uint32_t*           mCpNum)
    : Base(subsystem)
    , MAS_Prec(mMAS)
    , masses(mMasses)
    , cpNum(mCpNum)
{
    preconditioner_id = 1;
}

void MAS_Preconditioner::assemble()
{
    double collision_num = *cpNum;
    gipc::Timer timer{"precomputing mas Preconditioner"};
    int         triplet_number  = 0;
    uint32_t*   indices = calculate_subsystem_bcoo_indices(triplet_number);
    MAS_Prec.setPreconditioner_bcoo(system_bcoo_matrix(),
                                    system_bcoo_rows(),
                                    system_bcoo_cols(),
                                    indices,
                                    get_offset(),
                                    triplet_number,
                                    collision_num);

    if(step != s_mas_last_frame)
    {
        s_mas_last_frame = step;
        s_mas_newton = 0;
    }
    else
    {
        s_mas_newton++;
    }

    align_export_mas_newton("Output/mas-align",
                            step,
                            s_mas_newton,
                            MAS_Prec,
                            (const void*)system_bcoo_matrix(),
                            system_bcoo_rows(),
                            system_bcoo_cols(),
                            triplet_number,
                            get_offset());

    s_mas_pcg = 0;
}

void MAS_Preconditioner::apply(muda::CDenseVectorView<Float> r,
                              muda::DenseVectorView<Float>  z)
{
    MAS_Prec.preconditioning((double3*)r.data(), (double3*)z.data());

    align_export_mas_apply("Output/mas-align",
                           step,
                           s_mas_newton,
                           s_mas_pcg,
                           (const double3*)r.data(),
                           (const double3*)z.data(),
                           MAS_Prec.totalNodes);
    s_mas_pcg++;
}
}  // namespace gipc
