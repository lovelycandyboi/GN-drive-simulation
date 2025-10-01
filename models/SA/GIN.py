                                                                                                    
import math
from torch_geometric.utils import degree
class GIN:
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

    def aggregate(self, max_degree):
        proc_0 = [self.ivp_num, self.ivp_num, self.sum + self.mul]
        proc_1 = [self.ivp_num, self.ivp_num+self.edge_attr_depth+self.SA_width, self.relu+self.sum]
        result = 0
        if max_degree == 0:
            result = proc_0[0] + proc_0[1] + proc_0[2]
        elif max_degree == 1:
            result = proc_0[0] + max(proc_0[1], proc_1[0]) + max(proc_0[2], proc_1[1]) + proc_1[2]
        elif max_degree == 2:
            result = proc_0[0] + max(proc_0[1], proc_1[0]) + max(max(proc_0[2], proc_1[1]), proc_1[0]) + max(proc_1[2], proc_1[1]) + proc_1[2]
        else:
            result = proc_0[0] + max(proc_0[1], proc_1[0]) + max(max(proc_0[2], proc_1[1]), proc_1[0])  
            + max(proc_1[2], max((proc_1[1]-(self.SA_width+self.ivp_num)+1), proc_1[0]))*(max_degree-2)
            + max(proc_1[2], (proc_1[1]-(self.SA_width+self.ivp_num)+1)) + proc_1[2]
        result = result * math.ceil(self.hidden_dim/self.SA_width)
        return result

    def applyVertex(self):
        result = 0
        #transform_0 = 2*self.ivp_num + math.ceil((2*self.hidden_dim)/self.SA_width)*(math.ceil(self.hidden_dim)*(self.ivp_num + self.SA_width + self.SA_width))
        transform_0 = 2*self.ivp_num + math.ceil((2*self.hidden_dim)/self.SA_width)*(self.hidden_dim + self.SA_width + self.SA_depth)
        #transform_0 = 2*self.ivp_num + (self.hidden_dim + self.hidden_dim*2 + self.SA_depth)
        batchnorm   = math.ceil((self.hidden_dim*2)/self.SA_width)*(self.sum + self.sqrt + self.div + self.sum + self.sum)
        #transform_1 = 2*self.ivp_num + math.ceil((self.hidden_dim)/self.SA_width)*(math.ceil((2*self.hidden_dim)/self.SA_width)*(self.ivp_num + self.SA_width + self.SA_width))
        transform_1 = 2*self.ivp_num + math.ceil((self.hidden_dim)/self.SA_width)*((2*self.hidden_dim + self.SA_width + self.SA_depth))
        #transform_1 = 2*self.ivp_num + ((2*self.hidden_dim + self.hidden_dim + self.SA_depth))
        result = transform_0 + batchnorm + transform_1
        return result

    def GINConv(self, max_degree):
        if max_degree == None or max_degree < 0:
            return

        #result = 0
        #result = result + self.aggregate(max_degree) 
        #result = result + self.applyVertex()
        a = self.aggregate(max_degree)
        b = self.applyVertex()
        result = a+b
        return result*self.layers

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
        #self.cur_cycle = self.cur_cycle + self.GINConv(max_degree)
        #self.cur_cycle = self.cur_cycle + self.pool()
        #self.cur_cycle = self.cur_cycle + self.read_out()
        a = self.GINConv(max_degree)
        b = self.pool()
        c = self.read_out()      
        self.cur_cycle = self.cur_cycle+a+b+c

if __name__ == "__main__":
    pass
