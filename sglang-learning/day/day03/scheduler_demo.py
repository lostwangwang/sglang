import zmq

context = zmq.Context()

socket = context.socket(zmq.PULL)
socket.bind("tcp://127.0.0.1:5555")

print("Scheduler 等待请求...")

while True:
    obj = socket.recv_pyobj()

    print("收到请求:", obj)
    print("请求类型:", type(obj))
    print("请求 ID:", obj["rid"])
    print("Token IDs:", obj["input_ids"])