                                                                                                    
import math
from torch_geometric.utils import degree
class PNA:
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
            sqrt:int = 4,
            shift:int = 1,
            log:int = 5,
            min:int = 1,
            max:int = 1):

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


    def ApplyEdge(self, max_degree):
        edge_attr = (self.edge_attr_depth+self.ivp_num)+(max_degree*math.ceil(self.SA_width/self.hidden_dim))*(self.ivp_num+self.edge_attr_depth+self.hidden_dim+self.SA_width)+(self.mul+self.sum+self.shift)
        Wj = (self.ivp_num*2) + (self.ivp_num+self.hidden_dim+self.SA_width) + self.ivp_num
        Wi = (self.ivp_num*2) + (self.ivp_num+self.hidden_dim+self.SA_width) 
        hide_latency = self.ivp_num
        return edge_attr + Wi + Wj - hide_latency

    def aggregate(self, max_degree):
        scale = self.sum + self.log + self.div
        mean = self.sum*max_degree + self.div
        std = ((self.mul+self.sum)*max_degree + self.div)+self.sum+self.relu+self.sum+self.sqrt
        min = self.min*max_degree
        max = self.max*max_degree
        return math.ceil(self.hidden_dim/self.ivp_num)*(mean+std+min+max + 4*(self.mul + self.sum + self.div))

    def ApplyVertex(self):
        result = self.ivp_num + self.ivp_num
        result = result + self.SA_depth + (self.hidden_dim+13) + self.SA_width
        return result

    def PNAConv(self, max_degree):
        if max_degree == None or max_degree < 0:
            return

        result = 0
        result = result + self.ApplyEdge(max_degree) 
        result = result + self.aggregate(max_degree)
        result = result + self.ApplyVertex()
        return result*self.layers

    def pool(self):
        return math.ceil(self.hidden_dim/self.SA_width) * self.ivp_num
        
    def read_out(self):
        return math.ceil((self.hidden_dim/2)/self.SA_width)*(self.hidden_dim+self.SA_width+1) + (self.hidden_dim/2) 

    def get_max_degree(self, batch):
        row = batch.edge_index[0]                     # source nodes (out-degree)
        deg = degree(row, num_nodes=batch.num_nodes)  # [#nodes] float tensor
        max_degree = int(deg.max().item())
        return max_degree

    def run(self, batch):
        self.batch_cnt = self.batch_cnt + 1
        max_degree = self.get_max_degree(batch)
        self.cur_cycle = self.cur_cycle + self.PNAConv(max_degree)
        self.cur_cycle = self.cur_cycle + self.pool()
        self.cur_cycle = self.cur_cycle + self.read_out()

if __name__ == "__main__":
    pass
