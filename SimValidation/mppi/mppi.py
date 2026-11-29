"""
@authors:
  Grady Williams, Autonomous Control and Decision Systems Laboratory, Georgia Institute of Technology, USA
  Ihab S. Mohamed, Vehicle Autonomy and Intelligence Lab, Indiana University, Bloomington, USA
  Xinlei Zhang, Intelligent and Control Lab, North Carolina State University, USA

@brief:
  Implementation of MPPI control strategies using GPU acceleration via PyCUDA.
  
  This module implements the Model Predictive Path Integral (MPPI) controller, which is a
  sampling-based optimal control algorithm that:
  1. Samples multiple trajectories with injected noise
  2. Evaluates costs for each trajectory in parallel on GPU
  3. Computes a weighted average control update using path integrals
  4. Maintains a receding horizon control sequence
"""
import logging
import os
import atexit
import warnings
from typing import Callable, Optional, Tuple, Union

import numpy as np
import scipy.signal
from jinja2 import Template

import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from pycuda.curandom import XORWOWRandomNumberGenerator
from pycuda import gpuarray
from pycuda.elementwise import ElementwiseKernel

logger = logging.getLogger(__name__)

_CUDA_CONTEXT = None
_CUDA_CONTEXT_OWNER = False
_CUDA_CONTEXT_PUSH_DEPTH = 0


def _ensure_cuda_context():
    """Create a CUDA context lazily, after the node process has started."""
    global _CUDA_CONTEXT, _CUDA_CONTEXT_OWNER, _CUDA_CONTEXT_PUSH_DEPTH

    try:
        current_context = cuda.Context.get_current()
    except cuda.LogicError:
        current_context = None

    if current_context is not None:
        return current_context

    if _CUDA_CONTEXT is not None:
        _CUDA_CONTEXT.push()
        _CUDA_CONTEXT_PUSH_DEPTH += 1
        return _CUDA_CONTEXT

    device_index = int(os.environ.get("CUDA_DEVICE", "0"))
    try:
        cuda.init()
        device = cuda.Device(device_index)
        _CUDA_CONTEXT = device.retain_primary_context()
        _CUDA_CONTEXT.push()
        _CUDA_CONTEXT_PUSH_DEPTH = 1
        _CUDA_CONTEXT_OWNER = True
        logger.info("Using CUDA primary context on device %d: %s", device_index, device.name())
        return _CUDA_CONTEXT
    except cuda.Error as exc:
        raise RuntimeError(
            "Failed to initialize CUDA for MPPI. Confirm the process can access the GPU "
            "and that CUDA_DEVICE points to a valid device."
        ) from exc


def _cleanup_cuda_context():
    global _CUDA_CONTEXT, _CUDA_CONTEXT_PUSH_DEPTH

    if _CUDA_CONTEXT is None:
        return

    while _CUDA_CONTEXT_PUSH_DEPTH > 0:
        try:
            cuda.Context.pop()
        except cuda.Error:
            break
        _CUDA_CONTEXT_PUSH_DEPTH -= 1

    if _CUDA_CONTEXT_OWNER:
        try:
            _CUDA_CONTEXT.detach()
        except cuda.Error:
            pass

    _CUDA_CONTEXT = None


atexit.register(_cleanup_cuda_context)

class MPPI_Controller:
    """
    Model Predictive Path Integral (MPPI) controller. Samples and evaluates trajectories in parallel
    on the GPU, then computes a weighted average control update via path integrals.
    
    Key Features:
    - GPU-accelerated parallel trajectory sampling and evaluation
    - Receding horizon control with smooth control sequence updates
    - Configurable exploration noise and cost functions
    - CUDA kernel compilation for real-time performance
    """

    def __init__(
        self,
        state_dim: int,                    # Dimension of the state vector (e.g., [x, y, v, yaw])
        control_dim: int,                  # Dimension of the control vector (e.g., [accel, angular_vel])
        num_samples: int,                  # Number of trajectory samples for optimization
        time_horizon: float,               # Prediction horizon in seconds
        control_freq: float,               # Control frequency in Hz
        exploration_variance: float,       # Variance of exploration noise for sampling
        kinematics: Union[str, Tuple[str, Callable[[], dict]]],  # Robot dynamics model (CUDA code + params)
        state_costs: Union[str, Tuple[str, Callable[[], dict]]], # Cost function (CUDA code + params)
        SG_window: int = 51, # Savitzky-Golay window size
        SG_PolyOrder: int = 3, # Savitzky-Golay polynomial order
        initialization_policy: Optional[Callable[[np.ndarray], np.ndarray]] = None,  # Policy for new timesteps
        num_optimization_iterations: int = 1,  # Number of optimization iterations per control step
        policy_args: Optional[Tuple[Callable, str, Callable[[], dict]]] = None,     # Additional policy parameters
        block_dim: Tuple[int, int, int] = (32, 1, 1),  # CUDA block dimensions for parallel execution
        lambda_: float = 1.0,              # Temperature parameter for softmax cost weighting
        cost_range: Tuple[float, float] = (-1e13, 1e13),  # Range for cost clipping
        # --- AdaptiveSafeMPPI additions (defaults reproduce the original zsgMPPI behaviour) ---
        noise_type: str = "normal",        # "normal": du = std_n * N(0,1);  "nln": du = std_n * LN * N(0,1) (log-MPPI)
        nln_params: Optional[Tuple[float, float]] = None,  # (mu, sigma) of the normal underlying LN = exp(N(mu, sigma))
        u_min: Tuple[float, float] = (-2.0, -0.5),  # hard clip of u + du, per control channel
        u_max: Tuple[float, float] = (2.0, 0.5),
        seed: Optional[int] = None,        # seed for the GPU random generator (None = random)
        brake_fraction: float = 0.0        # share of samples whose linear command is scaled by a fixed factor in
                                           # (0, 1) ("braking samples"); 0 = original behaviour
    ):
        self.cuda_context = _ensure_cuda_context()
        self.state_dim = state_dim
        self.control_dim = control_dim
        self.block_dim = block_dim

        # Savitzky-Golay filter parameters
        self.SG_window = SG_window
        self.SG_PolyOrder = SG_PolyOrder
        
        # Adjust number of samples to fit CUDA block structure
        self.num_samples = block_dim[0] * ((num_samples - 1) // block_dim[0] + 1)
        # Calculate number of timesteps based on horizon and frequency
        self.num_timesteps = int(time_horizon * control_freq)
        self.dt = 1.0 / control_freq  # Time step duration

        # Initialize control sequence matrix
        self.U = np.zeros((self.num_timesteps, control_dim), dtype=np.float32)
        self.nominal_sequence = np.zeros(self.num_timesteps * state_dim, dtype=np.float32)  # 1D Nominal trajectory

        # Initialize random number generator for exploration noise
        if seed is None:
            self.generator = XORWOWRandomNumberGenerator()
        else:
            _seeds = np.random.RandomState(seed).randint(1, 2**31 - 1, size=1 << 16).astype(np.int32)
            self.generator = XORWOWRandomNumberGenerator(
                seed_getter=lambda n: gpuarray.to_gpu(_seeds[:n] if n <= _seeds.size else
                                                      np.resize(_seeds, n)))

        # Noise distribution and control bounds (AdaptiveSafeMPPI additions)
        if noise_type not in ("normal", "nln"):
            raise ValueError("noise_type must be 'normal' or 'nln'")
        if noise_type == "nln" and nln_params is None:
            raise ValueError("noise_type='nln' needs nln_params=(mu, sigma)")
        self.noise_type = noise_type
        self.nln_params = nln_params
        self.u_min = np.asarray(u_min, dtype=np.float32)
        self.u_max = np.asarray(u_max, dtype=np.float32)
        self.brake_fraction = float(brake_fraction)
        self.noise_override = None   # tests only: dict(normal=gpuarray[, lognormal=gpuarray]) of raw samples
        # Scale raw samples by std_n on the GPU (no host round trip); index i -> control channel i % control_dim
        self._scale_normal = ElementwiseKernel(
            "float *du, const float *z, const float *std, int cdim",
            "du[i] = std[i % cdim] * z[i]", "scale_normal")
        self._scale_nln = ElementwiseKernel(
            "float *du, const float *z, const float *ln, const float *std, int cdim",
            "du[i] = std[i % cdim] * ln[i] * z[i]", "scale_nln")
        # Path-integral weighted average on the GPU: out[m] = sum_k w[k] * seqs[k, m]
        self._weighted_sum = SourceModule("""
        __global__ void weighted_sum(const float* seqs, const float* w, float* out, int K, int M)
        {
            int m = blockIdx.x * blockDim.x + threadIdx.x;
            if (m >= M) return;
            float acc = 0.0f;
            for (int k = 0; k < K; k++) acc += w[k] * seqs[k * M + m];
            out[m] = acc;
        }
        """).get_function("weighted_sum")
        # Generate random control variations for trajectory sampling
        # du_d = self.generator.gen_normal(
        #     self.num_samples * self.num_timesteps * control_dim,
        #     np.float32
        # )
        self.du = None # will be set in rollouts()
        
        logger.info("Trajectories are sampled from standard Normal distribution.")

        # MPPI algorithm parameters
        self.exploration_variance = exploration_variance
        self.num_optimization_iterations = num_optimization_iterations
        self.lambda_ = lambda_
        self.cost_range = cost_range
        
        # Create control filter for smooth sequence updates
        # This filter helps smooth control transitions and shifts the sequence forward
        self.control_filter = np.convolve(np.array([0, 0, 1, 0, 0]),
                                          np.array([1, 0, 0]))
        
        # Set the initialization policy for new timesteps in the horizon
        if initialization_policy is None:
            self.initialization_policy = self.default_initialization_policy
        else:
            self.initialization_policy = initialization_policy

        # Set parameters in dictionary that will be transferred to GPU
        self.param_dict = {
            "lambda_": np.array([self.lambda_], dtype=np.float32),
            "control_filter": self.control_filter,
            "du": self.du
        }

        # Handle kinematics (robot dynamics) code and parameters
        if (type(kinematics) is list or type(kinematics) is tuple):
            kinematics_code = kinematics[0]      # CUDA code string
            self.kinematics_param_getter = kinematics[1]  # Function to get current parameters
            self.kinematics_arrs = self.kinematics_param_getter()  # Current parameter values
        else:
            kinematics_code = kinematics
            self.kinematics_param_getter = None
            self.kinematics_arrs = {}

        # Handle state cost function code and parameters
        if (type(state_costs) is list or type(state_costs) is tuple):
            costs_code = state_costs[0]          # CUDA code string
            self.costs_param_getter = state_costs[1]  # Function to get current parameters
            self.costs_arrs = self.costs_param_getter()  # Current parameter values
        else:
            costs_code = state_costs
            self.costs_param_getter = None
            self.costs_arrs = {}
        
        # Set the importance sampling policy for trajectory evaluation
        if (policy_args is None):
            self.policy = self.default_policy
            cuda_policy = self.default_cuda_policy()
            self.policy_param_getter = None
            self.policy_arrs = {}
        if (policy_args is not None):
            self.policy = policy_args[0]
            cuda_policy = policy_args[1]
            self.policy_param_getter = policy_args[2]
            self.policy_arrs = self.policy_param_getter()

        # Generate and compile CUDA code for parallel trajectory sampling and evaluation
        # This creates the GPU kernels that will be executed during optimization
        self.cuda_functions = self.get_cuda_functions(cuda_policy,
                                                      kinematics_code,
                                                      costs_code)
        
    """ @brief: The default control policy (All zeros) which the controller samples around """    
    def default_policy(self, x):
        """Returns a zero control command - baseline policy for sampling"""
        return np.zeros(self.control_dim)
    
    def default_initialization_policy(self, x, args=[]):
        """Returns a zero control command for new timesteps in the horizon"""
        return np.zeros(self.control_dim)
    
    def reset_controls(self) -> None:
        """Reset the control sequence to the default policy values"""
        for i in range(self.num_timesteps):
            self.U[i, :] = self.initialization_policy(np.zeros(self.state_dim, dtype=np.float32))

    """ @brief: Compile the CUDA code and returns a callable function to perform parallel sampling, and 
            returns addresses for CUDA constant arrays U_d and policy_params """
    def get_cuda_functions(self, cuda_policy, kinematics, state_costs):
        """
        Generate compiled cuda code which can be called during optimization.
        This function:
        1. Combines all CUDA code templates (policy, kinematics, costs, rollouts)
        2. Compiles the combined code into GPU kernels
        3. Returns function handles and memory addresses for GPU execution

        Arguments:
        cuda_policy -- string of cuda code for making policy predictions.
        dynamics -- string of cuda code for making dynamics predictions.
        state_costs -- string of cuda code for computing state_costs

        Returns:
        func -- Compiled CUDA function handle for rollout kernel
        U_d -- GPU memory address for control sequence
        policy_adrs -- Dictionary of policy parameter GPU addresses
        kinematics_adrs -- Dictionary of kinematics parameter GPU addresses
        costs_adrs -- Dictionary of cost parameter GPU addresses
        """
        # Combine all CUDA code templates into one compilation unit
        rollout_kernel = self.cuda_headers() + cuda_policy + kinematics + state_costs + self.cuda_rollouts()
        
        # First see if the compilation is successful
        try:
            SourceModule(rollout_kernel)
        except cuda.CompileError:
            """ If compilation is not succesful print the code with linenumbers and the pycuda error message """
            self.debug_printout(rollout_kernel)
            
        """ If we were successful compile the code, otherwise this will tell us the error
            and linenumber where it occured. """
        mod = SourceModule(rollout_kernel)
        func = mod.get_function("rollout_kernel")
        U_d = mod.get_global("U_d")[0]
        
        # Get the addresses for policy, dynamics and cost parameters in GPU memory
        policy_adrs = {}
        for arr_name in self.policy_arrs:
            policy_adrs[arr_name] = mod.get_global(arr_name)[0]
        kinematics_adrs = {}
        for arr_name in self.kinematics_arrs:
            kinematics_adrs[arr_name] = mod.get_global(arr_name)[0]
        costs_adrs = {}
        for arr_name in self.costs_arrs:
            costs_adrs[arr_name] = mod.get_global(arr_name)[0]
        return func, U_d, policy_adrs, kinematics_adrs, costs_adrs

    """ @brief: Print out cuda code in an easy to read format for debugging compilation errors"""
    def debug_printout(self, rollout_kernel):
        """Print CUDA code with line numbers when compilation fails"""
        rollout_kernel_debug = rollout_kernel.split('\n')
        count = 0
        print("CUDA compilation failed")
        print()
        print("=====================================")
        print()
        for line in rollout_kernel_debug:
            logger.info("%d %s \n" % (count, line))
            count += 1
        print()
        print("=====================================")

    """ @brief: Transfer policy, dynamics, and cost parameters to device memory """    
    def params_to_cuda(self, policy_params_adrs, kinematics_params_adrs,
                       costs_params_adrs):
        """
        Transfer all parameters from CPU to GPU memory for CUDA kernel execution.
        This ensures the GPU kernels have access to the latest parameter values.
        """
        # Transfer policy parameters to GPU constant memory
        if (self.policy_param_getter is not None):
            policy_params = self.policy_param_getter()
            for key in policy_params_adrs:
                gpu_arr = self.on_gpu(policy_params[key])
                cuda.memcpy_dtod(policy_params_adrs[key], gpu_arr.ptr,
                                 gpu_arr.nbytes)
        
        # Transfer the kinematics parameters to CUDA constant memory
        if (self.kinematics_param_getter is not None):
            kinematics_params = self.kinematics_param_getter()
            for key in kinematics_params_adrs:
                gpu_arr = self.on_gpu(kinematics_params[key])
                cuda.memcpy_dtod(kinematics_params_adrs[key], gpu_arr.ptr,
                                 gpu_arr.nbytes)

        # Transfer the cost parameters to CUDA constant memory
        if (self.costs_param_getter is not None):
            costs_params = self.costs_param_getter()
            for key in costs_params_adrs:
                gpu_arr = self.on_gpu(costs_params[key])
                cuda.memcpy_dtod(costs_params_adrs[key], gpu_arr.ptr,
                                 gpu_arr.nbytes)

    """ @brief: Check if any returned values have Nans/Infs """ 
    def numerical_check(self, costs, control_variations):
        """
        Perform numerical stability checks on computed costs and control variations.
        This prevents the controller from producing invalid control outputs.
        
        Returns:
        fail -- Boolean indicating if numerical issues were detected
        """
        # Do some NaN/Infinity checking
        fail = False
        if np.isnan(np.sum(costs)):
            warnings.warn("Nan Deteced in Costs", UserWarning)
            indices = np.isfinite(costs)
            for i in range(self.num_samples):
                if (not indices[i]):
                    costs[i] = float("inf")
            fail = True
        if (np.isnan(np.sum(control_variations))):
            control_variations = np.nan_to_num(control_variations)
            warnings.warn("Nan/Infinity deteced in control variations",
                          UserWarning)
            fail = True
        if (np.sum(costs) == 0):
            warnings.warn("Normalizer is zero", UserWarning)
            fail = True
        return fail
    
    """ @brief: Rollouts computes an update to the internal control sequence maintained by the controller """
    def rollouts(self, state, std_n, R, weights, targets, cost_baseline=None):
        """
        Generate and evaluate trajectories on the GPU. Then compute a reward weighted average
        of the trajectories and update the nominal control sequence according to the path
        integral update law.
        
        This is the core MPPI algorithm that:
        1. Samples multiple trajectories with injected noise
        2. Evaluates costs for each trajectory in parallel on GPU
        3. Computes weighted control updates using path integrals
        4. Updates the nominal control sequence

        Arguments:
        state -- The current state of the system
        R -- Control cost matrix for regularization
        std_n -- Standard deviation of the injected control noise for exploration
        weights, targets -- Cost function parameters (weights for state errors, target values)
        cost_baseline -- Baseline cost for numerical stability (if None, uses min cost)

        Returns:
        min_cost -- The minimum cost over all the trajectories (indicates performance)
        """
        self.lambda_ = self.param_dict["lambda_"][0]

        # Generate the control noise for this optimization step, entirely on the GPU
        # (zsgMPPI downloaded it, scaled it on the CPU and uploaded it again).
        n_noise = self.num_samples * self.num_timesteps * self.control_dim
        std_nd = self.on_gpu(std_n, dtype=np.float32)           # Noise standard deviations
        if self.noise_override is not None:
            z_d = self.noise_override["normal"]
        else:
            z_d = self.generator.gen_normal(n_noise, np.float32)
        du_d = gpuarray.empty(n_noise, dtype=np.float32)       # Control variations [K, N, control_dim]
        if self.noise_type == "normal":
            self._scale_normal(du_d, z_d, std_nd, np.int32(self.control_dim))
        else:
            # log-MPPI (Mohamed et al.): du = std_n * LN * N(0,1), LN = exp(N(mu, sigma)) as in log-MPPI_ros
            if self.noise_override is not None:
                ln_d = self.noise_override["lognormal"]
            else:
                ln_d = self.generator.gen_log_normal(n_noise, np.float32,
                                                     float(self.nln_params[0]), float(self.nln_params[1]))
            self._scale_nln(du_d, z_d, ln_d, std_nd, np.int32(self.control_dim))
        self.du_d = du_d

        self.control_filter = self.param_dict["control_filter"]

        # Transfer all arrays to GPU memory for parallel computation
        R_d = self.on_gpu(R, dtype=np.float32)                 # Control cost matrix
        state_d = self.on_gpu(state)                            # Initial state
        costs_d = gpuarray.zeros(self.num_samples, dtype=np.float32)  # Cost storage for later use
        nominal_sequence_d = gpuarray.zeros(self.num_timesteps *
                                            self.state_dim,
                                            dtype=np.float32)   # Nominal (noise-free) state trajectory
        U_d = self.on_gpu(self.U)                              # Current nominal control sequence
        weights_d = self.on_gpu(weights)                        # Cost weights
        targets_d = self.on_gpu(targets)                        # Target states
        
        # Unpack CUDA functions and memory addresses
        rollout_kernel, U_d_adr, policy_params_adrs, kinematics_params_adrs, costs_params_adrs = self.cuda_functions
        
        # Transfer nominal control sequence nominal_sequance_d to CUDA constant memory for U_d 
        cuda.memcpy_dtod(U_d_adr, U_d.ptr, U_d.nbytes)
        
        # Transfer all parameters to GPU memory
        self.params_to_cuda(policy_params_adrs, kinematics_params_adrs,
                            costs_params_adrs)
        
        # Set CUDA execution configuration for parallel processing
        blocksize = self.block_dim
        gridsize = ((self.num_samples - 1) // self.block_dim[0] + 1, 1, 1)
        
        # Launch the CUDA kernel for parallel trajectory simulation
        # This executes the rollout kernel on the GPU with multiple threads
        rollout_kernel(costs_d,
                       du_d,
                       state_d,
                       std_nd,
                       R_d,
                       weights_d,
                       targets_d,
                       nominal_sequence_d,
                       grid=gridsize,
                       block=blocksize)
        
        # Wait for GPU computation to complete
        cuda.Context.synchronize()
        
        # Retrieve results from GPU memory back to CPU
        costs = costs_d.get()  # Cost for each trajectory
        self.last_costs = costs

        # After the kernel, du_d holds the executed (clipped) controls u + du of every sample.
        M = self.num_timesteps * self.control_dim
        best_sample_index = int(np.argmin(costs))
        self.best_sample_index = best_sample_index
        self.best_sample_cost = float(costs[best_sample_index])
        self.best_sample_control_sequence = du_d[best_sample_index * M:(best_sample_index + 1) * M].get().reshape(
            (self.num_timesteps, self.control_dim))

        # Retrieve the nominal state sequence (driven by the noise-free control sequence) from GPU memory back to CPU
        self.nominal_sequence = nominal_sequence_d.get().reshape((self.num_timesteps, self.state_dim))

        min_cost = np.min(costs)  # Best trajectory cost
        if (cost_baseline is None):
            cost_baseline = min_cost  # Use minimum cost as baseline for numerical stability

        # Transform costs using softmax with temperature parameter lambda
        # Lower costs get higher weights, higher costs get lower weights
        transformed_costs = np.exp(-(1.0 / self.lambda_) *
                                   (costs.astype(np.float64) - cost_baseline))
        normalizer = np.sum(transformed_costs)  # Sum for normalization
        self.normalizer = float(normalizer)
        weights_k = (transformed_costs / normalizer).astype(np.float32)  # Normalize to sum to 1
        self.sample_weights = weights_k

        # Path-integral update on the GPU: control_update = sum_k w_k * (u + du)_k
        w_d = gpuarray.to_gpu(weights_k)
        update_d = gpuarray.empty(M, dtype=np.float32)
        self._weighted_sum(du_d, w_d, update_d, np.int32(self.num_samples), np.int32(M),
                           block=(256, 1, 1), grid=((M + 255) // 256, 1))
        control_update = update_d.get().reshape((self.num_timesteps, self.control_dim))
        
        # Smooth the resulting control sequence by Savitsky Galoy filter
        control_update = self.savitsky_galoy(control_update)
        # The SG filter can overshoot the hard clip slightly; keep the nominal sequence (and so the executed
        # command U[0]) inside the bounds (AdaptiveSafeMPPI addition).
        control_update = np.clip(control_update, self.u_min, self.u_max)

        # Update the control sequence if the update is numerically valid
        if np.isfinite(control_update).all():
            self.U = control_update
        return min_cost
    
    """@brief: Smooth the resulting control sequence by Savitsky Galoy filter"""    
    def savitsky_galoy(self, control_update):
        new_update = np.zeros_like(control_update)
        for i in range(self.control_dim):
            new_update[:, i] = scipy.signal.savgol_filter(control_update[:, i],
                                                          self.SG_window,
                                                          self.SG_PolyOrder,
                                                          mode='mirror')
        return new_update

    """@brief: Compute an approximation to the optimal control """   
    def compute_control(self, state, cost_params, cost_baseline=None):
        """
        Main control computation function that:
        1. Runs multiple optimization iterations
        2. Returns the optimal control to execute
        3. Updates the control sequence for the next timestep
        
        Arguments:
        state -- The current state of the system
        cost_params -- tuple/list containing R (control cost matrix), std_n (exploration standard deviation),
                       and the weights and targets (cost parameters).

        Keywards Arguments:
        cost_baseline -- Value to subtract from the costs when computing the control update. If None
                         then the minimum value of all the sampled trajectories is used.

        Returns:
        u - control to execute (first element of control sequence)
        min_cost - the minimum cost over all the trajectories (performance indicator)
        """
        # Unpack cost parameters
        std_n, R, weights, targets = cost_params
        
        # Run multiple optimization iterations to refine the control sequence
        for i in range(self.num_optimization_iterations):
            min_cost = self.rollouts(state,
                                    std_n,
                                    R,
                                    weights,
                                    targets,
                                    cost_baseline=cost_baseline)
            
        # Extract the control to execute (first timestep of the sequence)
        u = self.U[0, :]
        self.optimal_control_sequence = self.U.copy()
        
        # Slide the control sequence down one-timestep (receding horizon)
        # This implements the core MPC principle: execute first control, shift horizon forward
        U_new = np.zeros_like(self.U)
        for i in range(self.control_dim):
            # Apply control filter to smooth transitions and shift sequence forward
            U_new[:, i] = np.convolve(self.U[:, i], self.control_filter)[3:-3]
        
        # Fill the new timestep at the end of the horizon with initial policy
        U_new[-1, :] = self.initialization_policy(state)
        
        # Update the control sequence for next iteration
        self.U = U_new
        
        # Return the control to execute and performance metric
        return u, min_cost
    
    """@brief: Transform a numpy array into a gpuarray for GPU computation """    
    def on_gpu(self, a, dtype=np.float32):
        """
        Convert a numpy array to a GPU array for parallel computation.
        
        Arguments:
        a -- Input numpy array
        dtype -- Data type for GPU array (default: float32 for performance)
        
        Returns:
        a_d -- GPU array ready for CUDA kernel execution
        """
        a = a.flatten()  # Ensure 1D array for GPU transfer
        a = np.require(a, dtype=dtype, requirements=['A', 'O', 'W', 'C'])  # Ensure proper memory layout
        a_d = gpuarray.to_gpu(a)  # Transfer to GPU
        return a_d
    
    """@brief: Cuda code for the default return zero policy."""    
    def default_cuda_policy(self):
        """
        Generate CUDA code for the default policy that returns zero control.
        This is used when no custom policy is provided.
        """
        default_policy_template = Template("""

        __device__ void compute_policy(float* input, float* u, int input_dim, int output_dim)
        {
            int i;
            for (i = 0; i < output_dim; i++) {
                u[i] = 0;  // Return zero control for all dimensions
            }
        }

        """)
        return default_policy_template.render()

    """@brief: Headers to include for cuda compilation """
    def cuda_headers(self):
        """
        Generate CUDA header code with necessary includes and constant memory declarations.
        This sets up the GPU memory structure for the control sequence.
        """
        header_template = Template("""                       
        #include <math.h>      // Mathematical functions (cos, sin, sqrt, etc.)
        #include <stdio.h>     // Standard I/O functions
        #include <float.h>     // Import FLT_EPSILON for numerical precision
        
        // Declare constant memory for control sequence (accessible by all GPU threads)
        __device__ __constant__ float U_d[{{timesteps}}*{{control_dim}}];
        """)
        return header_template.render(timesteps=self.num_timesteps,
                                      control_dim=self.control_dim)

    """@brief: Path integral control cuda code for sampling and evaluating trajectories """
    def cuda_rollouts(self):
        """
        Generate CUDA kernel code for parallel trajectory simulation and cost evaluation.
        
        This kernel:
        1. Simulates multiple trajectories in parallel using different control variations
        2. Computes costs for each trajectory based on state and control costs
        3. Uses shared memory for efficient data access within thread blocks
        4. Implements the core MPPI algorithm on GPU for maximum performance
        
        Returns:
        Compiled CUDA kernel template with all parameters substituted
        """
        rollout_kernel_template = Template("""
        __device__ inline float clamp_linear(float val) {
            // Pure clamp for linear channel (accel or linear vel); bounds are constructor settings
            const float L_MIN = {{u_min0}}f;
            const float L_MAX = {{u_max0}}f;
            // return min(max(val, L_MIN), L_MAX) with fast intrinsics
            return fminf(fmaxf(val, L_MIN), L_MAX);
        }

        __device__ inline float clamp_angular(float val) {
            // Pure clamp for angular channel (omega); bounds are constructor settings
            const float W_MIN = {{u_min1}}f;
            const float W_MAX = {{u_max1}}f;
            return fminf(fmaxf(val, W_MIN), W_MAX);
        }
        
                                           
        // Compute control costs for regularization
        __device__ float get_control_costs(float* u, float* du, float* R)
        {
            int i;
            float cost = 0;
            for (i = 0; i < {{control_dim}}; i++) {
                // Control cost formula: 0.5 * u^T * R * u + u^T * R * du + 0.5 * du^T * R * du
                cost += 0.5*(1 - (1.0/{{exploration_variance}}))*(R[i]*du[i]*du[i]) + R[i]*du[i]*u[i] + 0.5*R[i]*u[i]*u[i];
            }
            return cost;
        }

        // Main CUDA kernel for parallel trajectory simulation
        __global__ void rollout_kernel(float* costs_d, float* ran_vec, float* init_state,
                                       float* std_nd, float* R_d, float* weights, float* targets, float* nominal_seq_d)
        {
            // Get thread and block indices for parallel execution
            int bdx = blockIdx.x;    // Block index (which trajectory)
            int tdx = threadIdx.x;   // Thread index within block
            int tdy = threadIdx.y;   // Secondary thread index for data loading

            // Initialize shared memory for efficient data access within thread block
            __shared__ float state_shared[{{BLOCK_DIM_X}}*({{state_dim}} + {{control_dim}})];      // State variables
            __shared__ float control_var_shared[{{BLOCK_DIM_X}}*{{control_dim}}];                   // Control variables
            __shared__ float std_n[{{control_dim}}];                                               // Noise standard deviations
            __shared__ float R[{{control_dim}}];                                                   // Control cost matrix

            // Initialize local pointers to shared memory
            float *s, *u, *du;

            // Set up pointers to state and control variables in shared memory
            s = &state_shared[tdx*({{state_dim}} + {{control_dim}})];           // State vector
            u = &state_shared[tdx*({{state_dim}} + {{control_dim}}) + {{state_dim}}];  // Control vector
            du = &control_var_shared[tdx*{{control_dim}}];                       // Control variations

            // Initialize trajectory cost variables
            float running_cost = 0;  // Cost for current timestep
            float cost = 0;          // Total trajectory cost

            // Load noise parameters and control cost matrix into shared memory
            for (int i = tdy; i < {{control_dim}}; i+= blockDim.y)
            {
                std_n[i] = std_nd[i];  // Noise standard deviations
                R[i] = R_d[i];         // Control cost matrix
            }

            // Load initial state into shared memory
            for (int i = tdy; i < {{state_dim}}; i+=blockDim.y)
            {
                s[i] = init_state[i];  // Initial state values
            }

            // Synchronize all threads in the block before starting simulation
            __syncthreads();

             /*<----Start of simulation loop (i.e., the main program loop) -----> */
            for (int i = 0; i < {{timesteps}}; i++)
            {   
                // Get the initial control estimate from the feedback controller
                // In Vanilla MPPI, this is the default policy that returns zero control
                compute_policy(s, u, {{state_dim}}, {{control_dim}});
                __syncthreads();

                // Get the nominal control and control variation for current timestep
                for (int j = tdy; j < {{control_dim}}; j+=blockDim.y)
                {
                    u[j] = U_d[i*{{control_dim}} + j];  // Nominal control from sequence

                    // choice 1: without the noise-free control (currently commented out)
                    //du[j] = ran_vec[(blockDim.x*bdx + tdx)*{{timesteps}}*{{control_dim}} + i*{{control_dim}} + j];  // Random variation
                    
                    // choice 2: with the noise-free control
                    if ((tdx == 0 && bdx == 0))
                    {
                        du[j] = 0;
                    }
                    else
                    {
                        du[j] = ran_vec[(blockDim.x*bdx + tdx)*{{timesteps}}*{{control_dim}} + i*{{control_dim}} + j];
                    }
                }

                // apply constraints to (u + du) and redefine du := u_clamped - u
                for (int j = tdy; j < {{control_dim}}; j+=blockDim.y)
                {
                    float u_raw = u[j] + du[j];
                    float u_clamped = (j == 0) ? clamp_linear(u_raw) : clamp_angular(u_raw);
                    {% if brake_start < num_rollouts %}
                    // braking samples (AdaptiveSafeMPPI): the last samples scale the linear command by
                    // alpha in (0, 1), evenly spread over those samples, for the whole horizon
                    int idx_b = blockDim.x*bdx + tdx;
                    if (j == 0 && idx_b >= {{brake_start}}) {
                        u_clamped *= ((float)(idx_b - {{brake_start}}) + 0.5f) / {{brake_count}}.0f;
                    }
                    {% endif %}
                    du[j] = u_clamped - u[j];  // effective (constrained) variation
                }

                // Save the actual control used (nominal + variation) for cost computation
                for (int j = tdy; j < {{control_dim}}; j+= blockDim.y)
                {
                    ran_vec[(blockDim.x*bdx + tdx)*{{timesteps}}*{{control_dim}} + i*{{control_dim}} + j] = u[j] + du[j];
                }

                // Save the nominal state sequence (commented out if don't have the noise-free nominal control)
                if (tdx == 0 && bdx == 0 && tdy == 0)
                {
                    for (int j = 0; j < {{state_dim}}; j++)
                    {
                        nominal_seq_d[i*{{state_dim}} + j] = s[j];
                    }
                }
                __syncthreads();

                // Update state using robot kinematics (only one thread per trajectory)
                if (tdy == 0){
                    kinematics(s, u, du, {{dt}});  // Call kinematics function with current control
                }
                __syncthreads();  // Wait for state update to complete

                // Compute costs for current timestep (only one thread per trajectory)
                if (tdy == 0)
                {
					running_cost = get_state_cost(s, weights, targets, i, {{timesteps}});  // State-dependent cost
                    // Clamp costs to prevent numerical issues
                    if (isnan(running_cost) || running_cost > {{max_cost}})
                    {
                        running_cost = {{max_cost}};  // Cap maximum cost
                    }
                    else if (running_cost < {{min_cost}})
                    {
                        running_cost = {{min_cost}};  // Floor minimum cost
                    }
                    cost += running_cost;  // Accumulate state cost
                    cost += get_control_costs(u, du, R);  // Add control cost
                }
                __syncthreads();  // Synchronize before next timestep
            }
            /* <------- End of the simulation loop ----------> */

            // Write back the final trajectory cost to global memory
            if (tdy == 0)
            {
                costs_d[(blockDim.x*bdx + tdx)] = cost*{{dt}};  // Scale by timestep
            }
        }
        """)
        return rollout_kernel_template.render(
            dt=self.dt,                                    # Time step duration
            state_dim=self.state_dim,                       # State vector dimension
            control_dim=self.control_dim,                   # Control vector dimension
            timesteps=self.num_timesteps,                   # Number of prediction timesteps
            num_rollouts=self.num_samples,                  # Number of trajectory samples
            exploration_variance=self.exploration_variance, # Exploration noise variance
            max_cost=self.cost_range[1],                    # Maximum allowed cost
            min_cost=self.cost_range[0],                    # Minimum allowed cost
            lambda_=self.lambda_,                           # Temperature parameter
            BLOCK_DIM_X=self.block_dim[0],                 # CUDA block dimension
            u_min0="%.6f" % self.u_min[0], u_max0="%.6f" % self.u_max[0],   # hard clip bounds
            u_min1="%.6f" % self.u_min[1], u_max1="%.6f" % self.u_max[1],
            brake_start=self.num_samples - int(round(self.brake_fraction * self.num_samples)),
            brake_count=max(int(round(self.brake_fraction * self.num_samples)), 1))
