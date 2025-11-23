#!/usr/bin/env python3
"""
Test script for ComfyUI feature visualization workflow via WebSocket API
Tests the LTFeatureVisualization and LTActivationAtlas nodes with text conditioning
"""

import json
import uuid
import websocket
import time
import sys
import random

# ComfyUI server configuration
SERVER_ADDRESS = "127.0.0.1:8188"
CLIENT_ID = str(uuid.uuid4())

def create_workflow(seed=None):
    """Create the feature visualization workflow with proper parameters"""

    if seed is None:
        seed = random.randint(0, 0xffffffff)  # Ensure seed is within valid range
    else:
        seed = seed % 0x100000000  # Clamp to 32-bit range

    workflow = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {
                "ckpt_name": "zavychromaxl_v30.safetensors"
            }
        },
        "2": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": "a beautiful detailed cat with bright eyes, photorealistic",
                "clip": ["1", 1]
            }
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": "blurry, low quality, distorted",
                "clip": ["1", 1]
            }
        },
        "4": {
            "class_type": "LTGaussianLatent",
            "inputs": {
                "channels": 4,
                "width": 1024,
                "height": 1024,
                "batch_size": 1,
                "mean": 0,
                "std": 1,
                "seed": seed,
                "control_after_generate": "fixed"
            }
        },
        "5": {
            "class_type": "LTFeatureVisualization",
            "inputs": {
                "model": ["1", 0],
                "layer_name": "input_blocks.1.1.conv",
                "channel": 0,
                "num_iterations": 256,
                "learning_rate": 0.05,
                "image_size": 224,
                "tv_weight": 0.0001,
                "l2_weight": 0.00001,
                "use_augmentation": True,
                "seed": seed,
                "positive": ["2", 0],
                "negative": ["3", 0]
            }
        },
        "6": {
            "class_type": "LTActivationAtlas",
            "inputs": {
                "model": ["1", 0],
                "latent": ["4", 0],
                "layer_name": "input_blocks.4.1.transformer_blocks.0.attn1.to_q",
                "channels": "0,1,2,3",
                "timestep": 500,
                "positive": ["2", 0],
                "negative": ["3", 0]
            }
        }
    }

    return workflow

def queue_prompt(workflow):
    """Send workflow to ComfyUI queue"""
    prompt = {
        "prompt": workflow,
        "client_id": CLIENT_ID
    }

    # Connect to WebSocket
    ws = websocket.WebSocket()
    ws.connect(f"ws://{SERVER_ADDRESS}/ws?clientId={CLIENT_ID}")

    # Send the prompt
    import requests
    response = requests.post(f"http://{SERVER_ADDRESS}/prompt", json=prompt)

    if response.status_code == 200:
        result = response.json()
        prompt_id = result.get('prompt_id')
        print(f"✓ Queued prompt with ID: {prompt_id}")
        return prompt_id, ws
    else:
        print(f"✗ Failed to queue prompt: {response.text}")
        ws.close()
        return None, None

def wait_for_execution(prompt_id, ws):
    """Wait for workflow execution to complete"""
    print("⏳ Waiting for execution...")

    while True:
        try:
            message = ws.recv()
            if isinstance(message, str):
                data = json.loads(message)

                if data['type'] == 'status':
                    status_data = data['data']
                    if 'sid' in status_data:
                        print(f"  Status: Queue remaining: {status_data.get('status', {}).get('exec_info', {}).get('queue_remaining', 0)}")

                elif data['type'] == 'execution_start':
                    print("  🚀 Execution started")

                elif data['type'] == 'executing':
                    node = data['data'].get('node')
                    if node:
                        print(f"  ⚙️ Executing node: {node}")
                    elif data['data'].get('prompt_id') == prompt_id and node is None:
                        print("✓ Execution completed!")
                        return True

                elif data['type'] == 'execution_error':
                    print(f"✗ Execution error: {data['data']}")
                    return False

        except websocket.WebSocketTimeoutException:
            continue
        except Exception as e:
            print(f"✗ WebSocket error: {e}")
            return False

def run_test(test_name, seed=None):
    """Run a single test"""
    print(f"\n{'='*50}")
    print(f"Test: {test_name}")
    print(f"{'='*50}")

    # Create workflow
    workflow = create_workflow(seed)
    print(f"Seed: {seed if seed else 'random'}")

    # Queue and execute
    prompt_id, ws = queue_prompt(workflow)

    if prompt_id and ws:
        success = wait_for_execution(prompt_id, ws)
        ws.close()

        if success:
            print(f"✓ Test '{test_name}' passed!")
            return True
        else:
            print(f"✗ Test '{test_name}' failed!")
            return False
    else:
        print(f"✗ Test '{test_name}' failed to queue!")
        return False

def main():
    """Run all tests"""
    print("ComfyUI Feature Visualization API Test")
    print("=" * 50)

    # Check server connection
    import requests
    try:
        response = requests.get(f"http://{SERVER_ADDRESS}/system_stats")
        if response.status_code != 200:
            print(f"✗ Cannot connect to ComfyUI server at {SERVER_ADDRESS}")
            sys.exit(1)
        print(f"✓ Connected to ComfyUI server at {SERVER_ADDRESS}")
    except Exception as e:
        print(f"✗ Cannot connect to ComfyUI server at {SERVER_ADDRESS}: {e}")
        sys.exit(1)

    # Run tests
    tests = [
        ("Basic Feature Visualization", 42),
        ("Random Seed Test", None),
        ("Max Seed Value Test", 0xffffffff),
        ("Text Conditioning Test", 12345),
    ]

    results = []
    for test_name, seed in tests:
        result = run_test(test_name, seed)
        results.append((test_name, result))
        time.sleep(2)  # Small delay between tests

    # Summary
    print("\n" + "=" * 50)
    print("Test Summary")
    print("=" * 50)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{status}: {test_name}")

    print(f"\nTotal: {passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed!")
        sys.exit(0)
    else:
        print(f"\n⚠️ {total - passed} test(s) failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()