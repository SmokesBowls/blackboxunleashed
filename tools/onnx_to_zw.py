import sys, json, onnx

def to_zw(onnx_path):
    m = onnx.load(onnx_path)
    g = m.graph
    inps  = []
    params= []
    name_to_init = {init.name: init for init in g.initializer}
    # Shapes best-effort (toy models only)
    for vi in g.input:
        if vi.name in name_to_init: continue
        dims = [d.dim_value if (d.dim_value>0) else 0 for d in vi.type.tensor_type.shape.dim]
        inps.append({"id": vi.name, "shape": dims or [], "dtype": "f32"})
    for init in g.initializer:
        dims = list(init.dims)
        params.append({"id": init.name, "shape": dims, "dtype": "f32"})
    ops = []
    for n in g.node:
        if n.op_type == "MatMul":
            ops.append({"type":"matmul","a":n.input[0],"b":n.input[1],"out":n.output[0]})
        elif n.op_type == "Relu":
            ops.append({"type":"relu","x":n.input[0],"out":n.output[0]})
        elif n.op_type == "Add":
            ops.append({"type":"add","a":n.input[0],"b":n.input[1],"out":n.output[0]})
        elif n.op_type == "Conv":
            # only handle 1x1 in/out, 3x3, pad=1, stride=1
            pads = next((a.ints for a in n.attribute if a.name=="pads"), [0,0,0,0])
            strides = next((a.ints for a in n.attribute if a.name=="strides"), [1,1])
            Wname = n.input[1]
            if Wname in name_to_init:
                W = name_to_init[Wname]
                if list(W.dims) == [1,1,3,3] and pads==[1,1,1,1] and strides==[1,1]:
                    # collapse NCHW [1,1,H,W] to [H,W] conv3x3
                    ops.append({"type":"conv3x3","x":n.input[0].lstrip(), "w":Wname, "out":n.output[0]})
                else:
                    raise SystemExit("Unsupported Conv (need 1x1x3x3 kernel, pad=1,stride=1)")
            else:
                raise SystemExit("Conv weight must be initializer")
        else:
            raise SystemExit(f"Unsupported op: {n.op_type}")
    zw = {"id":"from_onnx", "inputs":inps, "params":params, "ops":ops}
    return json.dumps(zw, indent=2)

if __name__ == "__main__":
    if len(sys.argv)<2:
        print("usage: python tools/onnx_to_zw.py model.onnx > graphs/from_onnx.zw"); sys.exit(1)
    print(to_zw(sys.argv[1]))
