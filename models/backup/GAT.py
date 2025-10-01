                                                                                                    
import math
import torch
from torch_geometric.utils import degree

class GAT:
    def __init__(
            self,
            RT_num:int = 32,
            RT_depth:int = 5,
            scatter_depth:int = 5,
            hidden_dim:int = 100,
            layers:int = 5,
            vertex_attr_depth:int = 173,
            edge_attr_depth:int = 13,

            sub:int = 1,
            sum:int = 1,
            relu:int = 1,
            exp:int = 4,
            leaky_relu:int = 7,
            mul:int = 3,
            div:int = 4,
            sqrt:int = 4,
            max:int = 1
            ):

        for k, v in locals().items():
            if k != "self":
                setattr(self, k, v)

        self.cur_cycle = 0
        self.batch_cnt = 0

    def reset(self):
        self.cur_cycle = 0
        self.batch_cnt = 0

    def print_avg_latency(self):
        avg_cycle = self.cur_cycle/self.batch_cnt
        avg_time  = avg_cycle * 1e-6
        print(f"avg latency: {avg_time} ms")

    def scatter(self, edge_index):
        src, dst = edge_index
        result = []
        for d in range(dst.max().item() + 1):
            neighbors = src[dst == d].tolist()
            neighbors.append(d)
            result.append(sorted(set(neighbors)))
        return result

    def GATConv(self, vertex_num, batch, max_degree):
        RT_wide = 2**self.RT_depth
        proj    = [math.ceil(self.hidden_dim/RT_wide), self.scatter_depth, 0]
        ###################################################################################
        #mp_gen  = [math.ceil(self.hidden_dim/RT_wide), self.scatter_depth, self.sum+self.leaky_relu+self.exp+self.sum+self.mul+self.sum]
        mp_gen  = [math.ceil(self.hidden_dim/RT_wide), self.scatter_depth, self.sum+self.leaky_relu+self.max]
        ###################################################################################
        post_process = self.div+self.relu
        result = self.RT_depth
        V_sets = self.scatter(batch.edge_index)
        latency_per_v = []
        for V_set in V_sets:
            proc_a_e = 0
            proc_b_e = 0
            for vid in V_set:
                proc_a_e = (vid+1)*mp_gen[0]
                proc_b_e = max(proc_a_e+mp_gen[1],proc_b_e)+mp_gen[2]
            latency_per_v.append(proc_b_e)
        result += 2*max(latency_per_v)
        ############################################################################################################
        result += (self.sub+self.exp+self.sum+self.div+self.mul+self.sum)*max_degree
        ############################################################################################################

        result += post_process
        result *= math.ceil(self.hidden_dim/self.RT_num)

        return result

    def BatchNorm(self):
        RT_wide = 2**self.RT_depth
        result = 0
        proc = [self.scatter_depth+4,self.sum+self.sum+self.sqrt+self.div+self.sum]
        result = result + proc[0]+(math.ceil(self.hidden_dim/RT_wide)-1)*max(proc[0],proc[1])+proc[1]
        return result

    def pool(self):
        RT_wide = 2**self.RT_depth
        result = self.sum*((2**self.scatter_depth))*math.ceil(self.hidden_dim/RT_wide)
        return result
        
    def read_out(self):
        RT_wide = 2**self.RT_depth
        dim = [self.hidden_dim, self.hidden_dim/2, 1]
        proj_0 = [self.RT_depth+math.ceil(dim[0]/RT_wide), self.relu]
        proj_1 = [self.RT_depth+math.ceil((dim[1])/RT_wide), self.relu]
        result = self.RT_depth + proj_0[0]  + (math.ceil(dim[1]/self.RT_num)-1)*max(proj_0[0],proj_0[1]) + max(proj_0[1], proj_1[0]) + (math.ceil(dim[2]/self.RT_num)-1)*max(proj_1[0],proj_1[1]) + proj_1[1]
        return result

    def get_max_degree(self, batch):
        row = batch.edge_index[0]                     # source nodes (out-degree)
        deg = degree(row, num_nodes=batch.num_nodes)  # [#nodes] float tensor
        max_degree = int(deg.max().item())
        return max_degree

    def run(self, batch):
        self.batch_cnt = self.batch_cnt + 1
        num_nodes = batch.x.size(dim=0)
        max_degree = self.get_max_degree(batch)
        vertex_num = batch.x.size(dim=0)
        self.cur_cycle = self.cur_cycle + self.layers*(self.GATConv(max_degree=max_degree, vertex_num=vertex_num, batch=batch)+self.BatchNorm())
        self.cur_cycle = self.cur_cycle + self.pool()
        self.cur_cycle = self.cur_cycle + self.read_out()

if __name__ == "__main__":
    pass
