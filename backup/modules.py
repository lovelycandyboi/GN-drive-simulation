import math

class GeMV:
    def __init__(self, hidden_dim, PE_num, ivp_num, latency):
        self.hidden_dim = hidden_dim
        self.PE_num = PE_num
        self.ivp_num = ivp_num

        self.input_ve_fifo = [[] for _ in range(self.ivp_num)]
        self.cnt = 0
        self.latency = latency
        self.output = [None for _ in range(self.ivp_num)]

    def reset(self):
        self.input_ve_fifo = [[] for _ in range(self.ivp_num)]
        self.cnt = 0

    def gen_input(self, hidden_dim, PE_num, node_num, ivp_num):
        self.input_ve_fifo = [[] for _ in range(ivp_num)]
        for i in range(math.ceil(hidden_dim/PE_num)):
            for j in range(math.ceil(node_num/ivp_num)):
                for k in range(ivp_num):
                    if k+j*ivp_num < node_num:
                        self.input_ve_fifo[k].append(k+j*self.ivp_num)
                    else:
                        self.input_ve_fifo[k].append(None)
        print(self.input_ve_fifo)
    def get_output(self, cycle):
        if self.latency - self.cnt == cycle:
            return self.output
        else:
            return [None for _ in range(self.ivp_num)]
    def is_done(self):
        return (len(self.input_ve_fifo[0]) == 0) & (self.cnt == 0)

    def run_GeMV(self):
        if self.is_done():
            return

        if self.cnt == 0:
            if len(self.input_ve_fifo[0])>0:
                self.cnt = self.latency
                self.output = []
                for iter in range(self.ivp_num):
                    self.output.append(self.input_ve_fifo[iter][0])
                    self.input_ve_fifo[iter].pop(0)
        else:
            self.cnt = self.cnt - 1
    def __str__(self):
        return f"(GeMV fifo {self.input_ve_fifo}, cycle:{self.cnt}, output {self.output})"
            


class RingScatter:
    def __init__(self, num_ivp:int = 32, ready_queue_depth:int = 4):
        self.num_ivp = num_ivp
        self.remain_cycle = 0
        self.queue = [None for _ in range(self.num_ivp)]

        self.ready_queue_depth = ready_queue_depth
        self.ready_queue_remain = 0
        self.ready_queue = [[] for _ in range(self.num_ivp)]

        self.neighbor_config = [[False for _ in range(self.num_ivp)] for _ in range(self.num_ivp)]
        self.last_neighbor_capture_cycle = [None for _ in range(self.num_ivp)]

    def reset(self):
        self.remain_cycle = 0
        self.queue = [None for _ in range(self.num_ivp)]

        self.ready_queue_remain = 0
        self.ready_queue = [[] for _ in range(self.num_ivp)]

        self.neighbor_conf = [[False for _ in range(self.num_ivp)] for _ in range(self.num_ivp)]
        self.last_neighbor_capture_cycle = [None for _ in range(self.num_ivp)]
    def is_done(self):
        return self.ready_queue_remain==0 & self.remain_cycle==0

    def init_neighbor_config(self, edge_idx):
        edge_idx = edge_idx.T
        for iter in edge_idx:
            self.neighbor_config[iter[0]][iter[1]] = True
        #breakpoint()

    def capture_neighbor(self, cycle):
        for idx, iter in enumerate(self.queue):
            #print(idx, iter, len(self.neighbor_config))
            if iter != None:
                node_id = (abs(iter))%self.num_ivp
                if self.neighbor_config[idx][node_id]:
                    self.last_neighbor_capture_cycle[node_id] = cycle

    def can_push(self):
        return self.ready_queue_remain < self.ready_queue_depth

    def ready_queue_push(self, data):
        if self.can_push():
            print(data)
            self.ready_queue_remain = self.ready_queue_remain + 1
            for i in range(self.num_ivp):
                self.ready_queue[i].append(data[i])

    def ready_queue_pop(self):
        self.ready_queue_remain = self.ready_queue_remain - 1
        res = []
        for i in range(self.num_ivp):
            res.append(self.ready_queue[i][0])
            self.ready_queue[i].pop(0)
        return res

    def run(self, cur_cycle):
        self.capture_neighbor(cur_cycle)
        print(self.ready_queue_remain, self.remain_cycle)
        if (self.ready_queue_remain > 0) and (self.remain_cycle == 0):
            self.queue = self.ready_queue_pop()
            self.remain_cycle = self.num_ivp
        elif self.remain_cycle > 0:
            self.queue = [self.queue[-1]] + self.queue[:-1]
            self.remain_cycle = self.remain_cycle - 1
    def __str__(self):
        return f"RingScatter({self.queue})"

class ProcQueue:
    def __init__(self, depth):
        self.depth = depth
        self.register = [None] * self.depth

    def reset(self):
        self.register = [None] * self.depth

    def shift_in(self, data, shift_en=True):
        if shift_en:
            self.register = [data] + self.register[:-1]
    def cur_proc_cnt(self):
        cnt = 0
        for iter in self.register:
            if iter != None:
                cnt = cnt+1
        return cnt
    def stat(self):
        return self.register[:]

    def next_process(self):
        return self.register[-1]

    def __str__(self):
        return f"ProcQueue({self.stat()})"

if __name__ == "__main__":
    gemv = GeMV(hidden_dim=8, PE_num=4, ivp_num=4, latency=2)
    
    gemv.gen_input(hidden_dim=gemv.hidden_dim,
                   PE_num=gemv.PE_num,
                   node_num=10,
                   ivp_num=gemv.ivp_num)

    for idx, fifo in enumerate(gemv.input_ve_fifo):
        print(f"IVP {idx}: {fifo}")

    cycle = 0
    while not gemv.is_done():
        gemv.run_GeMV()
        print(f"Cycle {cycle}: cnt={gemv.cnt}, FIFO[0]={gemv.input_ve_fifo[0]}")
        print(f"Get output 2: {gemv.get_output(2)}")
        print(f"Get output 1: {gemv.get_output(1)}")
        cycle += 1

    print(f"총 실행 사이클: {cycle}")

