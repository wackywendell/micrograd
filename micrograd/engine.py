class Operation:
    pass


class Constant(Operation):
    def __init__(self, value):
        self.value = float(value)

    def calc(self, *inputs):
        assert len(inputs) == 0
        return self.value

    def grad(self, value, *inputs):
        assert len(inputs) == 0
        return 0.0

    def __repr__(self):
        return repr(self.value)


class Add(Operation):
    def __init__(self):
        pass

    def calc(self, *inputs):
        return sum([i.data for i in inputs], start=0.0)

    def grad(self, value, *inputs):
        # Return the multiplicity of this value in the input list
        return sum(1 for v in inputs if v is value)

    def __repr__(self):
        return "+"


class Mul(Operation):
    def __init__(self):
        pass

    def calc(self, *inputs):
        value = 1.0
        for i in inputs:
            value *= i.data
        return value

    def grad(self, value, *inputs):
        # For each occurrence of `value` in the inputs, accumulate the product
        # of all other inputs' data (handles repeated operands like x*x).
        derivative = 0.0
        for idx, v in enumerate(inputs):
            if v is not value:
                continue
            prod = 1.0
            for j, other in enumerate(inputs):
                if j == idx:
                    continue
                prod *= other.data
            derivative += prod
        return derivative

    def __repr__(self):
        return "*"


class Pow(Operation):
    def __init__(self, exponent):
        self.exponent = exponent

    def calc(self, *inputs):
        assert len(inputs) == 1
        return inputs[0].data ** self.exponent

    def grad(self, value, *inputs):
        if value not in inputs:
            return 0.0
        assert len(inputs) == 1
        return self.exponent * (value.data ** (self.exponent - 1))

    def __repr__(self):
        return f"**{self.exponent}"


class ReLU(Operation):
    def __init__(self):
        pass

    def calc(self, *inputs):
        assert len(inputs) == 1
        value = inputs[0].data
        return value if value > 0 else 0.0

    def grad(self, value, *inputs):
        assert len(inputs) == 1
        if value not in inputs:
            return 0.0
        return 1.0 if value.data > 0 else 0.0


class Value:
    """stores a single scalar value and its gradient"""

    def __init__(self, op_or_value, _children=()):
        op = op_or_value
        if isinstance(op_or_value, (int, float)):
            assert len(_children) == 0
            op = Constant(op_or_value)

        children = tuple(Value.as_value(c) for c in _children)

        self.data = op.calc(*children)
        self.grad = 0
        self._prev = tuple(children)
        self._op = op

    @staticmethod
    def as_value(x):
        return x if isinstance(x, Value) else Value(x)

    def __add__(self, other):
        return Value(Add(), (self, other))

    def __mul__(self, other):
        return Value(Mul(), (self, other))

    def __pow__(self, other):
        assert isinstance(other, (int, float)), (
            "only supporting int/float powers for now"
        )
        return Value(Pow(other), (self,))

    def relu(self):
        return Value(ReLU(), (self,))

    """
    Set gradient of this node, and propagate to children of this node, recursively
    """

    def backpropagate(self):
        for child in set(self._prev):
            local_grad = self._op.grad(child, *self._prev)
            child.grad += local_grad * self.grad

    def backward(self):
        # topological order all of the children in the graph
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # go one variable at a time and apply the chain rule to get its gradient
        self.grad = 1
        for v in reversed(topo):
            v.backpropagate()

    def __neg__(self):  # -self
        return self * -1

    def __radd__(self, other):  # other + self
        return self + other

    def __sub__(self, other):  # self - other
        return self + (-other)

    def __rsub__(self, other):  # other - self
        return other + (-self)

    def __rmul__(self, other):  # other * self
        return self * other

    def __truediv__(self, other):  # self / other
        return self * other**-1

    def __rtruediv__(self, other):  # other / self
        return other * self**-1

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.grad})"
