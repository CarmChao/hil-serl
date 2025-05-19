import gymnasium as gym
import gymnasium.spaces
import jax
import numpy as np

import functools
import msgpack
import websockets.sync.client
from serl_launcher.wrappers import image_tools
from typing import Dict, Tuple
import time
import tree


def pack_array(obj):
    if (isinstance(obj, (np.ndarray, np.generic))) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")

    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }

    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }

    return obj


def unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])

    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])

    return obj


Packer = functools.partial(msgpack.Packer, default=pack_array)
packb = functools.partial(msgpack.packb, default=pack_array)

Unpacker = functools.partial(msgpack.Unpacker, object_hook=unpack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)


class WebsocketClientPolicy():
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 8000) -> None:
        self._uri = f"ws://{host}:{port}"
        self._packer = Packer()
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        print(f"Waiting for server at {self._uri}...")
        while True:
            try:
                conn = websockets.sync.client.connect(self._uri, compression=None, max_size=None)
                metadata = unpackb(conn.recv())
                return conn, metadata
            except ConnectionRefusedError:
                print("Still waiting for server...")
                time.sleep(5)

    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        data = self._packer.pack(obs)
        self._ws.send(data)
        response = self._ws.recv()
        if isinstance(response, str):
            # we're expecting bytes; if the server sends a string, it's an error.
            raise RuntimeError(f"Error in inference server:\n{response}")
        return unpackb(response)

    def reset(self) -> None:
        pass


class VlaWrapper(gym.Wrapper):
    def __init__(self, env):
        self.env = env
        self.action_horizon = 50
        self.last_results: Dict[str, np.ndarray] | None = None
        self.cur_step = 0

        self.img_key_mapping = {"side": "cam_high", "wrist": "cam_left_wrist"}
        self._render_height = 224
        self._render_width = 224

        self.ws_policy = WebsocketClientPolicy(
            host='127.0.0.1',
            port=8000,
        )

    def step(self, action: np.ndarray):
        observation = self.CollectVlaObservation()
        if self.last_results is None:
            start_time = time.time()
            self.last_results = self.ws_policy.infer(observation)
            end_time = time.time()
            print(f"Infer Time cost:",(end_time - start_time))
            self.cur_step = 0
        results = tree.map_structure(lambda x: x[self.cur_step, ...], self.last_results)
        print (f"get result: {results}")
        self.cur_step += 1
        if self.cur_step >= self.action_horizon:
            self.last_results = None
        return self.env.step(action)

    def CollectVlaObservation(self):
        qpos = self.env.curr_joint + self.env.curr_gripper_pos
        imgs = self.env.original_img
        def post_process_img(img):
            return image_tools.convert_to_uint8(
                image_tools.resize_with_pad(img, self._render_height, self._render_width)
            )
        obs = {
            'state': np.array(qpos),
            'images':
                {self.img_key_mapping[key]:post_process_img(imgs[key]) for key in imgs},
        }
        return obs
