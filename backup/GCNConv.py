                                                                                                    
import math
import copy
from .modules import *

class GCN_VPU:
    def __init__(
            self, 
            PE_num:int = 32,
            ivp_num:int = 32,
            input_queue_depth:int = 32,

            sum_depth:int = 1,
            relu_depth:int = 1,
            mul_depth:int = 3,
            div_depth:int = 4,
            sqrt_depth:int = 4
            ):

        self.PE_num = PE_num
        self.ivp_num = ivp_num
        self.input_queue_depth = input_queue_depth

        self.neighbor = [False for i in range(self.ivp_num)]

        self.sum_depth = sum_depth
        self.relu_depth = relu_depth
        self.mul_depth = mul_depth
        self.div_depth = div_depth
        self.sqrt_depth = sqrt_depth
        
        self.vpu_pipe_src = ProcQueue(depth=self.relu_depth+self.div_depth+self.sum_depth)
        self.vpu_pipe_dst = ProcQueue(depth=self.sqrt_depth+self.div_depth)

    def init_neighbor_config(self, neighbor):
        for _ in range(self.ivp_num):
            self.neighbor[iter]=False
        for iter in neighbor:
            self.neighbor[iter]=True

    def neighbor_pass(self, input):
        if self.neighbor[abs(input)%100]:
            if input<0:
                self.vpu_pipe_dst.shift_in(input,shift_en=True)
            else:
                self.vpu_pipe_src.shift_in(input,shift_en=True)


class GCN:
    def __init__(
            self, 
            ivp_num:int = 32, 
            PE_num:int = 32, 
            hidden_dim:int = 100, 
            edge_attr_depth:int = 13,
            sum_depth:int = 1,
            relu_depth:int = 1,
            mul_depth:int = 3,
            div_depth:int = 4,
            sqrt_depth:int = 4):
        self.ivp_num = ivp_num
        self.PE_num = PE_num
        self.hidden_dim = hidden_dim
        self.rs = RingScatter(num_ivp=self.ivp_num, ready_queue_depth=4)
        self.edge_attr_depth = edge_attr_depth
        self.gemv = GeMV(self.hidden_dim, self.PE_num, self.ivp_num, PE_num+hidden_dim+edge_attr_depth)
        self.cycle = 0

    def reset(self):
        self.gemv.reset()
        self.rs.reset()

    def run_rs(self):
        self.rs.run(self.cycle) # run ring scatter

        # push messages to ring scatter
        output_0 = copy.deepcopy(self.gemv.get_output(self.PE_num+self.hidden_dim))
        output_1 = copy.deepcopy(self.gemv.get_output(self.PE_num+self.hidden_dim+self.edge_attr_depth))
        #breakpoint()
        if self.rs.can_push():
            if not (output_0[0] == None):
                for i in range(self.ivp_num):
                    if output_0[i] != None:
                        output_0[i] = -1*output_0[i]
                self.rs.ready_queue_push(output_0)
            if not (output_1[0] == None):
                self.rs.ready_queue_push(output_1)

    def run_gemv(self):
        if self.rs.can_push():
            self.gemv.run_GeMV()

    def run(self, batch):
        node_num = batch.num_nodes
        edge_index = batch.edge_index
        self.rs.init_neighbor_config(edge_index)
        self.gemv.gen_input(self.hidden_dim,self.PE_num,node_num,self.ivp_num)
        
        while True:
            #print(self.gemv)
            print(self.rs)
            self.run_rs()
            self.run_gemv()
            self.cycle = self.cycle + 1
            break_flag = self.rs.is_done() & self.gemv.is_done()
            print(self.rs.is_done(), self.gemv.is_done())
            if break_flag:
                break
            #if self.gemv.is_done():
            #    break

        breakpoint()
        return self.cycle*5


if __name__ == "__main__":
    def gen_input(hidden_dim, num_PE, num_node, num_ivp):
        input_fifo = [[] for _ in range(num_ivp)]
        for i in range(math.ceil(hidden_dim/num_PE)):
            for j in range(math.ceil(num_node/num_ivp)):
                for k in range(num_ivp):
                    if k+num_ivp*j < num_node:
                        input_fifo[k].append(k+num_ivp*j)
                    else:
                        input_fifo[k].append(None)
        return input_fifo

    hidden_dim = 21
    num_ivp = 4
    num_PE = 8
    num_node = 34
    x = gen_input(hidden_dim, num_PE, num_node, num_ivp)

 




