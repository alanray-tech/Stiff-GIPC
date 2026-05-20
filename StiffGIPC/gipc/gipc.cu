#include <GIPC.cuh>
#include <gipc/gipc.h>
#include <gipc/utils/timer.h>
#include <gipc/utils/json.h>
#include <fstream>
#include <iomanip>
#include <abd_system/abd_jacobi_matrix.h>

void GIPC::build_gipc_system(device_TetraData& tet)
{
    std::cout << "* Building GIPC system:" << std::endl;
    gipc::Timer::disable_all();
    
    // set up debug
    muda::Debug::debug_sync_all(false);

    std::cout << "- create ABD system..." << std::endl;
    m_abd_sim_data            = std::make_unique<gipc::ABDSimData>(*this, tet);
    m_abd_system              = std::make_unique<gipc::ABDSystem>();
    m_abd_system->parms.kappa        = 1e8;
    m_abd_system->parms.dt           = IPC_dt;
    m_abd_system->parms.mass_density = 1e5;  // alignment: match our solver's density=100000

    std::string config_dir = GIPC_ASSETS_DIR "scene/abd_system_config.json";

    gipc::Json json = gipc::Json::parse(std::ifstream(std::string{config_dir}));
    

    m_abd_system->parms.motor_speed = json["motor_speed"].get<double>();
    m_abd_system->parms.motor_strength = json["motor_strength"].get<double>();

    std::cout << "- create Global Linear System ..." << std::endl;

    m_global_linear_system = std::make_unique<gipc::GlobalLinearSystem>();

    std::cout << "* Finished building GIPC system." << std::endl;
}

void GIPC::init_abd_system()
{
    m_abd_sim_data->upload();
    m_abd_system->init_system(*m_abd_sim_data);

    // --- ALIGNMENT DUMP: print initial ABD state ---
    {
        auto& abd = m_abd_sim_data->device;
        auto  n   = abd_fem_count_info.abd_body_num;

        std::vector<gipc::Vector12>            h_q(n), h_q_tilde(n), h_gravity(n);
        std::vector<gipc::ABDJacobiDyadicMass> h_mass(n);
        std::vector<gipc::Matrix12x12>         h_mass_inv(n);

        cudaMemcpy(h_q.data(), abd.body_id_to_q.data(),
                   n * sizeof(gipc::Vector12), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_q_tilde.data(), abd.body_id_to_q_tilde.data(),
                   n * sizeof(gipc::Vector12), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gravity.data(), abd.body_id_to_abd_gravity.data(),
                   n * sizeof(gipc::Vector12), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_mass.data(), abd.body_id_to_abd_mass.data(),
                   n * sizeof(gipc::ABDJacobiDyadicMass), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_mass_inv.data(), abd.body_id_to_abd_mass_inv.data(),
                   n * sizeof(gipc::Matrix12x12), cudaMemcpyDeviceToHost);

        std::cout << "\n===== GIPC ABD INIT STATE DUMP (Layer 0) =====" << std::endl;
        std::cout << std::setprecision(15) << std::scientific;
        for (int i = 0; i < (int)n; ++i) {
            std::cout << "\n--- Body " << i << " ---" << std::endl;
            std::cout << "q[" << i << "] = [";
            for (int j = 0; j < 12; ++j)
                std::cout << (j ? ", " : "") << h_q[i](j);
            std::cout << "]" << std::endl;

            std::cout << "q_tilde[" << i << "] = [";
            for (int j = 0; j < 12; ++j)
                std::cout << (j ? ", " : "") << h_q_tilde[i](j);
            std::cout << "]" << std::endl;

            std::cout << "gravity_acc[" << i << "] = [";
            for (int j = 0; j < 12; ++j)
                std::cout << (j ? ", " : "") << h_gravity[i](j);
            std::cout << "]" << std::endl;

            std::cout << "mass_scalar[" << i << "] = " << h_mass[i].mass() << std::endl;

            std::cout << "M_inv diag[" << i << "] = [";
            for (int j = 0; j < 12; ++j)
                std::cout << (j ? ", " : "") << h_mass_inv[i](j, j);
            std::cout << "]" << std::endl;
        }
        std::cout << "===== END DUMP =====\n" << std::endl;
    }
}

void GIPC::create_LinearSystem(device_TetraData& tet)
{
    std::cout << "    - create ABD Linear Subsystem ..." << std::endl;
    auto& abd = m_global_linear_system->create<gipc::ABDLinearSubsystem>(
        *this, *m_abd_system, *m_abd_sim_data);
    std::cout << "    - create FEM Linear Subsystem ..." << std::endl;
    auto& fem = m_global_linear_system->create<gipc::FEMLinearSubsystem>(*this, tet);


    std::cout << "- create PCG Solver" << std::endl;
    gipc::PCGSolverConfig cfg;
    cfg.global_tol_rate = pcg_threshold;
    auto& pcg           = m_global_linear_system->create<gipc::PCGSolver>(cfg);

    std::cout << "- create Preconditioner" << std::endl;
    
    m_global_linear_system->create<gipc::ABDPreconditioner>(abd, *m_abd_system, *m_abd_sim_data);

    if(pcg_data.P_type == 1)
    {

        m_global_linear_system->create<gipc::MAS_Preconditioner>(
            fem, pcg_data.MP, tet.masses, h_cpNum);
    }
    else
    {
        m_global_linear_system->create<gipc::DiagPreconditioner>();
    }
}