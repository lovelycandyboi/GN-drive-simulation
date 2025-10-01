                                                                                                    
import math
import torch
from torch_geometric.utils import degree
class GIN:
    def __init__(
            self,
            RT_num:int = 32,
            RT_depth:int = 5,
            scatter_depth:int = 5,
            hidden_dim:int = 100,
            layers:int = 5,
            vertex_attr_depth:int = 173,
            edge_attr_depth:int = 13,

            sum:int = 1,
            relu:int = 1,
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

    def GINConv(self, vertex_num, max_degree, edge_attr_set, batch):
        RT_wide = 2**self.RT_depth
        attr_set = 0
        for i in edge_attr_set:
            attr_set += len(i)
        result = self.scatter_depth+attr_set
        proc = [1, self.scatter_depth, max(self.mul+self.sqrt+self.div+self.sum,self.sum+self.relu+self.div+self.sum)]

        V_sets = self.scatter(batch.edge_index)
        latency_per_v = []
        for V_set in V_sets:
            proc_a_e = 0
            proc_b_e = 0
            for vid in V_set:
                proc_a_e = (vid+1)*proc[0]
                proc_b_e = max(proc_a_e+proc[1],proc_b_e)+proc[2]
            latency_per_v.append(proc_b_e)

        result += max(latency_per_v)*math.ceil(self.hidden_dim/self.RT_num)
        """
        RT_wide = 2**self.RT_depth
        attr_set = 0
        for i in edge_attr_set:
            attr_set += len(i)
        result = self.scatter_depth+attr_set
        proc = [vertex_num, self.scatter_depth, max(self.mul+self.sqrt+self.div+self.sum,self.sum+self.relu+self.div+self.sum)]
        result = result + proc[0]+(vertex_num*math.ceil(self.hidden_dim/self.RT_num)-1)*(max(proc[1]+proc[2],proc[0]+proc[1]))+proc[2]
        """
        return result

    def MLP(self, vertex_num):
        result = 0
        RT_wide = 2**self.RT_depth
        F_in = self.hidden_dim
        F_out = self.hidden_dim*2
        
        batchNorm_weight_ld_0 = ((self.scatter_depth+4) * math.ceil(F_in/RT_wide))
        result += batchNorm_weight_ld_0 + self.RT_depth
        proj_proc_0 = [math.ceil(F_in/RT_wide), self.scatter_depth, self.sum+self.sum+self.sqrt+self.div+self.mul+self.sum]
        #result += proj_proc_0[0]+max(proj_proc_0[1]+proj_proc_0[2], proj_proc_0[0]+proj_proc_0[1])*math.ceil(F_out/self.RT_num)*vertex_num
        result += proj_proc_0[0]*math.ceil(F_out/self.RT_num)*vertex_num + proj_proc_0[1] + proj_proc_0[2] 
        batchNorm_weight_ld_1 = ((self.scatter_depth+4) * math.ceil(F_out/RT_wide))
        result = result + batchNorm_weight_ld_1 + self.RT_depth
        proj_proc_1 = [math.ceil(F_out/RT_wide), self.scatter_depth, self.sum+self.sum+self.sqrt+self.div+self.mul+self.sum]
        #result += proj_proc_1[0]+max(proj_proc_1[1]+proj_proc_1[2], proj_proc_1[0]+proj_proc_1[1])*math.ceil(F_in/self.RT_num)*vertex_num
        result += proj_proc_1[0]*math.ceil(F_in/self.RT_num)*vertex_num + proj_proc_1[1] + proj_proc_1[2] 
        return result

    def pool(self):
        RT_wide = 2**self.RT_depth
        result = self.sum*((2**self.scatter_depth))*math.ceil(self.hidden_dim/RT_wide)
        return result
        
    def read_out(self):
        result = self.RT_depth + math.ceil(self.hidden_dim/(2**self.RT_depth))
        return result

    def get_max_degree(self, batch):
        row = batch.edge_index[0]                     # source nodes (out-degree)
        deg = degree(row, num_nodes=batch.num_nodes)  # [#nodes] float tensor
        max_degree = int(deg.max().item())
        return max_degree

    def remove_edge_attr_ld_redundancy(self, batch):
        unique_ele = [torch.unique(batch.edge_attr[:, i]) for i in range(batch.edge_attr.shape[1])]
        return unique_ele

    def run(self, batch):
        vertex_num = batch.x.size(dim=0)
        self.batch_cnt = self.batch_cnt + 1
        num_nodes = batch.x.size(dim=0)
        max_degree = self.get_max_degree(batch)
        edge_attr_set = self.remove_edge_attr_ld_redundancy(batch)
        ################################################# 내일 좀 더 수정
        self.cur_cycle += (vertex_num+max_degree)
        self.cur_cycle += (batch.edge_index.size(dim=1))+3*max_degree
        #################################################
        conv_latency = self.GINConv(vertex_num=vertex_num,max_degree=max_degree,edge_attr_set=edge_attr_set,batch=batch)
        mlp_latency = self.MLP(vertex_num)
        self.cur_cycle += self.layers*(conv_latency+mlp_latency)
        self.cur_cycle += self.pool()
        self.cur_cycle += self.read_out()

if __name__ == "__main__":
    pass
