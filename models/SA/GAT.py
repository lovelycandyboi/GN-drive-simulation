                                                                                                    
import math
from torch_geometric.utils import degree
class GAT:
    def __init__(
            self, 
            ivp_num:int = 32, 
            SA_width:int = 32, 
            SA_depth:int = 32, 
            hidden_dim:int = 64,
            W_dim:int = 64,
            layers:int = 5,

            sum:int = 1,
            relu:int = 1,
            leaky_relu:int = 5,
            mul:int = 3,
            div:int = 4,
            sqrt:int = 4,
            exp:int = 5):

        for k, v in locals().items():
            if k != "self":
                setattr(self, k, v)

        self.head = 4
        self.hd_per_head = self.hidden_dim / self.head
        self.cur_cycle = 0
        self.batch_cnt = 0
    def reset(self):
        self.cur_cycle = 0
        self.batch_cnt = 0

    def print_avg_latency(self):
        avg_cycle = self.cur_cycle/self.batch_cnt
        avg_time  = avg_cycle * 1e-6
        print(f"avg latency: {avg_time} ms")

    def GATConv(self, max_degree):
        if max_degree == None or max_degree < 0:
            return

        load_weight = self.W_dim * math.ceil(self.hidden_dim/self.SA_width)
        proc_0 = [self.ivp_num, self.ivp_num + self.hidden_dim + self.SA_width, self.ivp_num]
        proc_1 = [2+self.ivp_num+self.SA_width, (self.leaky_relu+self.sum+self.mul+self.exp)+(max_degree+self.mul+self.sum+self.relu)]

        result = 0
        result = (proc_0[0] + proc_0[1] + max(proc_1[0], proc_0[2]) + max(proc_1[1], proc_1[0])*(self.SA_width/self.hd_per_head - 1)+proc_1[1])*(self.hidden_dim/self.SA_width)
        result = result - (self.hidden_dim/self.SA_width - 1) * (proc_1[1] + min(proc_1[1],proc_0[1]))
        result = (result + load_weight) * self.layers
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
        self.batch_cnt = self.batch_cnt + 1
        max_degree = self.get_max_degree(batch)
        self.cur_cycle = self.cur_cycle + self.GATConv(max_degree)
        self.cur_cycle = self.cur_cycle + self.pool()
        self.cur_cycle = self.cur_cycle + self.read_out()

if __name__ == "__main__":
    pass
