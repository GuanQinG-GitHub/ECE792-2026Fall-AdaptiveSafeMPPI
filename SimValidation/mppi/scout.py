"""
@authors:
  Ihab S. Mohamed, Vehicle Autonomy and Intelligence Lab - Indiana University, Bloomington
  Xinlei Zhang

@brief:
  Definition of the differential-wheeled robot kinematics (Scout) and its state-dependent running cost.
"""
import numpy as np
from typing import Dict
from jinja2 import Template

class Scout:
    """
    Kinematics and running-cost model for a differential-wheeled robot (e.g., Scout).
    Provides CPU and CUDA implementations for state updates and cost evaluation.
    """

    def __init__(
        self,
        state_dim: int,
        dt: float,
        map_info: Dict[str, float],
        seed: int = 123
    ):
        self.state_dim = state_dim
        self.dt = dt

        self.map_size = int(map_info["map_size"])
        self.local_costmap_origin_x = float(map_info["costmap_origin_x"])
        self.local_costmap_origin_y = float(map_info["costmap_origin_y"])
        self.local_costmap_origin = np.array([self.local_costmap_origin_x, self.local_costmap_origin_y])
        self.local_costmap_resolution = float(map_info["costmap_resolution"])
        self.collision_cost = float(map_info["collision_cost"])
        self.footprint = float(map_info["footprint"])
        self.terminal_weight = float(map_info.get("terminal_weight", 100.0))

        # Initialize obstacle grid as 1D array for CUDA compatibility
        self.obstacle_grid = np.zeros((self.map_size * self.map_size,), dtype=np.float32)

        self.state = np.zeros(self.state_dim, dtype=np.float32)

    ''' @brief: Updatting the robot state (x, y, theta) '''    
    def update_state(self, s, u):
        self.kinematics(s, u)
        self.state = s
        return s

    def kinematics(self, s, u):
        # Set the control input: linear acceleration and angular velocity
        a, w = u
        # Update x, y, v, yaw of the vehicle
        s[0] += np.cos(s[3]) * s[2] * self.dt
        s[1] += np.sin(s[3]) * s[2] * self.dt
        s[2] += a * self.dt
        s[3] += w * self.dt

    ''' @brief: Returning the next state of the vehicle (x, y, v, yaw) '''    
    def update_kinematics(self, s, u):
        # Set the control input: linear acceleration and angular velocity
        a, w = u
        
        # add the velocity limits
        if (s[2] > 1.0 and a > 0.0):
            a = 0.0
        elif (s[2] < -1.0 and a < 0.0):
            a = 0.0

        # Update x, y, v, yaw of the vehicle
        s[0] += np.cos(s[3]) * s[2] * self.dt
        s[1] += np.sin(s[3]) * s[2] * self.dt
        s[2] += a * self.dt
        s[3] += w * self.dt
        return s

    ''' @brief: Calculating the running state and control costs ''' 
    def cost(self, s, u, cost_params):
        weights, targets, R = cost_params
        state_cost = np.sum(weights * (s - targets)**2)
        x_idx = int((s[0] - self.local_costmap_origin_x) /
                    self.local_costmap_resolution)
        y_idx = int((s[1] - self.local_costmap_origin_y) /
                    self.local_costmap_resolution)
        if (x_idx >= 0 and y_idx >= 0 and x_idx < self.map_size
                and y_idx < self.map_size
                and self.obstacle_grid[y_idx, x_idx] > 0):
            state_cost = float("inf")

        control_cost = np.sum(0.5 * u * R * u)
        return state_cost, control_cost

    # def plot_grid(self, results_rootpath, counter):
    #     plt.imshow(self.obstacle_grid, interpolation="nearest")
    #     plt.savefig(results_rootpath + '/costmap_{n}.png'.format(n=counter))
    #     np.savetxt(results_rootpath + '/costmap.csv',
    #                self.obstacle_grid,
    #                fmt='%s')
    #     # plt.show()

    def param_getter(self):
        return {
            "obstacle_grid": self.obstacle_grid,
            "origin": self.local_costmap_origin
        }

    ''' @brief: Updatting the local costmap each timestep '''    
    def update_obstacle_grid(self, local_costmap, costmap_updated_origin):
        self.obstacle_grid = local_costmap
        self.local_costmap_origin_x = np.array([costmap_updated_origin[0]])
        self.local_costmap_origin_y = np.array([costmap_updated_origin[1]])
        self.local_costmap_origin = costmap_updated_origin

    ''' @brief: The CUDA code of the robot kinematics '''     
    def cuda_kinematics(self):
        kinematics_template = Template("""
        __device__ void kinematics(float* s, float* u, float* du, float dt)
        {

            // The command is given as (u[0] + du[0]) for u0, and so on.
            float a = (u[0] + du[0]);
            float w = (u[1] + du[1]);
            
            // add the velocity limits
            if (s[2] > 1.0 && a > 0.0){
                a = 0.0;
            }
            else if (s[2] < -1.0 && a < 0.0){
                a = 0.0;
            }

            s[0] += __cosf(s[3])* s[2] *dt;
            s[1] += __sinf(s[3])* s[2] *dt;
            s[2] += a * dt;
            s[3] += w * dt;

         }
         """)
        return kinematics_template.render()

    ''' @brief: The CUDA code of the state-dependent cost and collision indicator function '''     
    def cuda_state_cost(self):
        state_cost_template = Template("""
            __device__ float obstacle_grid[{{map_size}}*{{map_size}}];
            __device__ __constant__ float origin[2];

            /* 
            @brief: multiply(): for computing the multiplication of two matrices
                where: 
                    m, n: the number of rows and columns for matrix A
                    p: the number of columns for matrix B
                    Note that: the number of columns of A  must be qual to the number of rows of B 
            */
            __device__ void multiply(float* mul, float* A, float* B, int m, int n, int p)
            {
                
                for(int i=0; i<m; i++)
                {
                    for(int j=0; j<p; j++)
                    {
                        mul[p*i+j] = 0;
                        for(int k=0;k<n; k++)
                        {
                            mul[p*i+j] = mul[p*i+j] + A[n*i+k] * B[p*k+j];
                        }
                    }
                }
            }

            /*
            @brief: sumMat(): for calculating the sum of two matrix, 
                where r: the number of rows,
                      c: the number of columns.
            */
            __device__ void sumMat(float *sum_, float *A, float *B, int r, int c)
            {
                for (int i = 0; i < c*r; ++i)
                    sum_[i] = A[i] + B[i];
            }

            /*
            @brief: get_crash(): a collision indicator function for checking out the collision with obstacles 
                based on the local costmap (i.e., 2D grid map) built by the robot on-board sensor.
            */
            __device__ int get_crash(float* s){
                int crash = 0;
                
                float origin_x = origin[0];
                float origin_y = origin[1];

                float c_theta = __cosf(s[3]);
                float s_theta = __sinf(s[3]);

                float point[3], rotated[3], world[3];
                int mx, my;
                float resolution = {{resolution}};
                
                /*
                    Sample 16 points over the square footprint. The footprint value is
                    treated as the half-width/half-height around the robot center.
                */
                float footprint_points[32] = {
                    -{{footprint}}, -{{footprint}},
                    -{{footprint}}, -{{third_footprint}},
                    -{{footprint}},  {{third_footprint}},
                    -{{footprint}},  {{footprint}},
                    -{{third_footprint}}, -{{footprint}},
                    -{{third_footprint}}, -{{third_footprint}},
                    -{{third_footprint}},  {{third_footprint}},
                    -{{third_footprint}},  {{footprint}},
                     {{third_footprint}}, -{{footprint}},
                     {{third_footprint}}, -{{third_footprint}},
                     {{third_footprint}},  {{third_footprint}},
                     {{third_footprint}},  {{footprint}},
                     {{footprint}}, -{{footprint}},
                     {{footprint}}, -{{third_footprint}},
                     {{footprint}},  {{third_footprint}},
                     {{footprint}},  {{footprint}}
                };
                
                // Rotation matrix between world and robot frames
                float rot[] = {c_theta, s_theta, 0,
                             -s_theta, c_theta, 0,
                              0,      0,   1};

                for (int i = 0; i < 16; i++){
                    point[0] = footprint_points[2*i];
                    point[1] = footprint_points[2*i + 1];
                    point[2] = 0;

                    // Transfer the robot's footprint point into world frame
                    multiply(rotated, rot, point, 3, 3, 1);
                    sumMat(world, rotated, s, 3, 1);

                    // Check the collision with obstacles
                    mx = int((world[0] - origin_x) / resolution);
                    my = int((world[1] - origin_y) / resolution);
                    if (mx >= 0 && my >= 0 && mx < {{map_size}} && my < {{map_size}}
                        && obstacle_grid[{{map_size}}*my + mx] > 0){
                        crash = 1;
                    }
                }
                return crash;
            }

            /*
            @brief: get_state_cost(): for computing the state-dependent running cost. 
            */
            __device__ float get_state_cost(float* s, float* weights, float* targets, int timestep, int num_timesteps)
            {
                float state_cost = 0;
                float cost_scale = 1.0;

                if (timestep == num_timesteps - 1){
                    cost_scale = {{terminal_weight}};
                }

                for (int i = 0; i < {{state_dim}}; i++) {
                    state_cost += cost_scale * weights[i]*(s[i] - targets[i])*(s[i] - targets[i]);
                }
                
                int x_idx, y_idx;
                float origin_x = origin[0];
                float origin_y = origin[1];
                
                x_idx = int((s[0] - origin_x ) / {{resolution}} );
                y_idx = int((s[1] - origin_y ) / {{resolution}} );
                
                if (x_idx >= 0 && y_idx >= 0 && x_idx < {{map_size}} && y_idx < {{map_size}} && (get_crash(s) > 0)){
                    state_cost += {{collision_cost}};
                }
               return state_cost;
            }
            """)
        return (state_cost_template.render(
            state_dim=self.state_dim,
            footprint=self.footprint,
            third_footprint=self.footprint / 3.0,
            terminal_weight=self.terminal_weight,
            map_size=self.map_size,
            collision_cost=self.collision_cost,
            resolution=self.local_costmap_resolution), self.param_getter)
