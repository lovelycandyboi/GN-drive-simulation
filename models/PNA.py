                                                                                                    
import math
import torch
from torch_geometric.utils import degree

class PNA:
    def __init__(
            self,
            RT_num:int = 32,
            RT_depth:int = 5,
            scatter_depth:int = 5,
            hidden_dim:int = 80,
            layers:int = 5,
            vertex_attr_depth:int = 173,
            edge_attr_depth:int = 13,
           
            log:int = 3,
            min:int = 1,
            max:int = 1,
            sum:int = 1,
            relu:int = 1,
            leaky_relu:int = 5,
            mul:int = 3,
            div:int = 4,
            sqrt:int = 4):

        for k, v in locals().items():
            if k != "self":
                setattr(self, k, v)

        self.cur_cycle = 0
        self.batch_cnt = 0

    def reset(self):
        self.cur_cycle = 0
        self.batch_cnt = 0
    def node_embedding(self, vertex_num, batch):
        v_embedding_offset = [119,5,12,12,10,6,6,2,2]
        temp = list([0])
        for i in range(len(v_embedding_offset)-1):
            temp.append(temp[i]+v_embedding_offset[i]) 
        temp = batch.x + torch.tensor(temp)

        def split_by_bound(row, bound):
            max_val = row.max().item()
            num_bins = (max_val // bound) + 1
            result = [[] for _ in range(num_bins)]
            for val in row.tolist():
                idx = val // bound
                result[idx].append(val)
            return result
        bound=32
        split_result = [split_by_bound(row, bound) for row in temp]
        result = 0
        for i in range(len(split_result[0])):
            read_list = list()
            result += len(split_result[0][i])
            for j in range(len(split_result)):
                for k in range(len(split_result[j][i])):
                    if split_result[j][i][k] not in read_list:
                        read_list.append(split_result[j][i][k])
            result += len(read_list)
            if len(read_list) != 0:
                result += vertex_num

        return result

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

    def ld_st_cycle(self,vertex_num):
        input_size = (self.RT_depth**2)*vertex_num*16
        bandwidth_per_cycle = 512
        return input_size/bandwidth_per_cycle

    def PNAConv(self, vertex_num, max_degree, batch):
        result = 0
        F_in = 3*self.hidden_dim
        F_out = self.hidden_dim
        RT_wide = 2**self.RT_depth
        proc = [math.ceil(F_in/RT_wide), self.scatter_depth, (self.min+self.max+self.sum+self.mul+self.sum)+self.div+self.div+self.sum+self.relu+self.sum+self.sqrt, self.sum+self.log+self.div+4*self.mul+4*self.div]
        #####################
        V_sets = self.scatter(batch.edge_index)
        latency_per_v = []
        for V_set in V_sets:
            proc_a_e = 0
            proc_b_e = 0
            for vid in V_set:
                proc_a_e = (vid+1)*proc[0]
                proc_b_e = max(proc_a_e+proc[1],proc_b_e)+proc[2]
            latency_per_v.append(proc_b_e)

        iteration = max(latency_per_v)


        ##########
        result += self.ld_st_cycle(vertex_num)+iteration*math.ceil(F_out/self.RT_num)+self.ld_st_cycle(vertex_num)


        F_in  = self.hidden_dim
        F_out = self.hidden_dim
        post_proc = [(self.scatter_depth+4) + (self.RT_depth) + (math.ceil((F_in*13)/RT_wide)), self.scatter_depth, self.sum+self.sum+self.sqrt+self.div+self.mul+self.sum]
        #result += self.ld_st_cycle(vertex_num)+proc[0] + proc[1] + (math.ceil(F_out/self.RT_num - 1))*max(proc[0]+proc[1], proc[2]) + proc[2]+self.ld_st_cycle(vertex_num)
        result += self.ld_st_cycle(vertex_num)+proc[0] + vertex_num*(proc[1] + (math.ceil(F_out/self.RT_num - 1))*max(proc[0]+proc[1], proc[2]) + proc[2])+self.ld_st_cycle(vertex_num)
        return result

    def pool(self,vertex_num):
        result = 0
        RT_wide = 2**self.RT_depth
        result += self.sum*((2**self.scatter_depth))*math.ceil(self.hidden_dim/RT_wide)
        result += self.ld_st_cycle(vertex_num)
        return result
        
    def read_out(self,vertex_num):
        result = 0
        result += self.ld_st_cycle(vertex_num)
        RT_wide = 2**self.RT_depth
        dim = [self.hidden_dim, self.hidden_dim/2, 1]
        proj_0 = [self.RT_depth+math.ceil(dim[0]/RT_wide), self.relu]
        proj_1 = [self.RT_depth+math.ceil((dim[1])/RT_wide), self.relu]
        result += self.RT_depth + proj_0[0]  + (math.ceil(dim[1]/self.RT_num)-1)*max(proj_0[0],proj_0[1]) + max(proj_0[1], proj_1[0]) + (math.ceil(dim[2]/self.RT_num)-1)*max(proj_1[0],proj_1[1]) + proj_1[1]
        result += self.ld_st_cycle(vertex_num)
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
        ################################################# 
        self.cur_cycle += self.node_embedding(vertex_num,batch)
        #########################
        self.cur_cycle += self.layers*self.PNAConv(vertex_num,max_degree,batch)
        self.cur_cycle += self.pool(vertex_num)
        self.cur_cycle += self.read_out(vertex_num)

if __name__ == "__main__":
    pass
