                                                                                                    
import math
from torch_geometric.utils import degree
class GCN:
    def __init__(
            self, 
            ivp_num:int = 32, 
            SA_width:int = 32, 
            SA_depth:int = 32, 
            hidden_dim:int = 100,
            W_dim:int = 100,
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

    def GCNConv(self, max_degree):
        if max_degree == None or max_degree < 0:
            return

        proc_0 = [self.W_dim+self.ivp_num, self.ivp_num + self.W_dim + self.SA_width, max(self.ivp_num, self.mul+self.sqrt+self.div+self.sum)]
        proc_1 = [self.ivp_num, self.ivp_num + self.edge_attr_depth + self.SA_width, self.mul+self.relu+self.div+self.sum]

        batch_norm = (self.sum + self.sqrt) + self.div + self.sum + self.mul + self.sum
        result = 0 
        if max_degree == 0:
            result = (proc_0[0] + proc_0[1] + proc_0[2])*self.layers
        elif max_degree == 1:
            result = (proc_0[0] + max(proc_0[1],proc_1[0]) + max(proc_0[2], proc_1[1]) + proc_1[2])*self.layers
        elif max_degree >= 2:
            result = (proc_0[0] + max(proc_0[1],proc_1[0]) + max(max(proc_0[2], proc_1[1]),proc_1[0]) + 
                    + (max_degree-2)*(max(max(proc_1[2], (proc_1[1]-(self.SA_width+self.ivp_num)+1)),proc_1[0])) 
                    + max(proc_1[2],(proc_1[1]-(self.SA_width+self.ivp_num)+1)) + proc_1[2] + batch_norm)

            #result = (proc_0[0] + max(proc_0[1],proc_1[0]) + max(max(proc_0[2], proc_1[1]),proc_1[0]) + 
            #        + (max_degree-2)*(max(max(proc_1[2],proc_1[1]),proc_1[0])) 
            #        + max(proc_1[2],proc_1[1]) + proc_1[2] + batch_norm)
        result = result * math.ceil(self.hidden_dim/self.SA_width) * self.layers
        return result

    def pool(self):
        return math.ceil(self.hidden_dim/self.SA_width) * self.ivp_num
        
    def read_out(self):
        return self.hidden_dim

    def get_max_degree(self, batch):
        row = batch.edge_index[0]                     # source nodes (out-degree)
        deg = degree(row, num_nodes=batch.num_nodes)  # [#nodes] float tensor
        max_degree = int(deg.max().item())
        return max_degree

    def run(self, batch):
        breakpoint()
        self.batch_cnt = self.batch_cnt + 1
        max_degree = self.get_max_degree(batch)
        self.cur_cycle = self.cur_cycle + self.GCNConv(max_degree)
        self.cur_cycle = self.cur_cycle + self.pool()
        self.cur_cycle = self.cur_cycle + self.read_out()

if __name__ == "__main__":
    pass
