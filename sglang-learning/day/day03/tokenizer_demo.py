import zmq
import pickle

context = zmq.Context()

socket = context.socket(zmq.PUSH)
socket.connect("tcp://127.0.0.1:5555")

obj = {
    "rid": "request_001",
    "input_ids": [100, 200, 300],
    "sampling_params": {
        "max_new_tokens": 32
    }
}

socket.send_pyobj(
    obj,
    protocol=pickle.HIGHEST_PROTOCOL
)

print("请求已发送")