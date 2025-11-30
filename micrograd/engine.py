from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable, Tuple, Union

Number = Union[int, float]


class Operation(ABC):
    def __call__(self, *children: Union["Value", Number]) -> "Value":
        return Value(self, tuple(as_value(c) for c in children))

    @abstractmethod
    def calc(self, *inputs: "Value") -> float:
        raise NotImplementedError

    @abstractmethod
    def grad(self, value: "Value", *inputs: "Value") -> float:
        raise NotImplementedError

    def __repr__(self) -> str:
        return self.__class__.__name__


@dataclass(frozen=True)
class Constant(Operation):
    value: float

    def __init__(self, value: Union[int, float]) -> None:
        object.__setattr__(self, "value", float(value))

    def calc(self, *inputs: Value) -> float:
        assert len(inputs) == 0
        return self.value

    def grad(self, value: Value, *inputs: Value) -> float:
        assert len(inputs) == 0
        return 0.0

    def __repr__(self) -> str:
        return repr(self.value)


class Add(Operation):
    def __init__(self) -> None:
        pass

    def calc(self, *inputs: Value) -> float:
        return sum((i.data for i in inputs), 0.0)

    def grad(self, value: Value, *inputs: Value) -> float:
        # Return the multiplicity of this value in the input list
        return sum(1 for v in inputs if v is value)

    def __repr__(self) -> str:
        return "+"


class Mul(Operation):
    def __init__(self) -> None:
        pass

    def calc(self, *inputs: Value) -> float:
        value = 1.0
        for i in inputs:
            value *= i.data
        return value

    def grad(self, value: Value, *inputs: Value) -> float:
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

    def __repr__(self) -> str:
        return "*"


class Pow(Operation):
    def __init__(self, exponent: Union[int, float]) -> None:
        self.exponent = exponent

    def calc(self, *inputs: Value) -> float:
        assert len(inputs) == 1
        return inputs[0].data ** self.exponent

    def grad(self, value: Value, *inputs: Value) -> float:
        if value not in inputs:
            return 0.0
        assert len(inputs) == 1
        return self.exponent * (value.data ** (self.exponent - 1))

    def __repr__(self) -> str:
        return f"**{self.exponent}"


class ReLU(Operation):
    def __init__(self) -> None:
        pass

    def calc(self, *inputs: Value) -> float:
        assert len(inputs) == 1
        value = inputs[0].data
        return value if value > 0 else 0.0

    def grad(self, value: Value, *inputs: Value) -> float:
        assert len(inputs) == 1
        if value not in inputs:
            return 0.0
        return 1.0 if value.data > 0 else 0.0

    def __repr__(self) -> str:
        return "ReLU"


class Value:
    """stores a single scalar value and its gradient"""

    __slots__ = ("data", "grad", "_prev", "_op")

    def __init__(
        self,
        op_or_value: Union[Operation, Number],
        _children: Iterable[Union["Value", Number]] = (),
    ) -> None:
        if isinstance(op_or_value, (int, float)):
            children: Tuple[Value, ...] = tuple(_children)  # type: ignore[arg-type]
            assert len(children) == 0
            op: Operation = Constant(op_or_value)
        else:
            assert isinstance(op_or_value, Operation)
            op = op_or_value
            children = tuple(as_value(c) for c in _children)

        self.data = op.calc(*children)
        self.grad: float = 0.0
        self._prev: Tuple[Value, ...] = children
        self._op: Operation = op

    def __add__(self, other: Union["Value", Number]) -> "Value":
        return Value(ADD, (self, as_value(other)))

    def __mul__(self, other: Union["Value", Number]) -> "Value":
        return Value(MUL, (self, as_value(other)))

    def __pow__(self, other: Number) -> "Value":
        assert isinstance(other, (int, float)), (
            "only supporting int/float powers for now"
        )
        return Value(Pow(other), (self,))

    def relu(self) -> "Value":
        return Value(RELU, (self,))

    """
    Set gradient of this node, and propagate to children of this node, recursively
    """

    def backpropagate(self) -> None:
        for child in set(self._prev):
            local_grad = self._op.grad(child, *self._prev)
            child.grad += local_grad * self.grad

    def backward(self) -> None:
        # topological order all of the children in the graph
        topo: list[Value] = []
        visited: set[Value] = set()

        def build_topo(v: Value) -> None:
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # go one variable at a time and apply the chain rule to get its gradient
        self.grad = 1.0
        for v in reversed(topo):
            v.backpropagate()

    def __neg__(self) -> "Value":  # -self
        return self * -1

    def __radd__(self, other: Union["Value", Number]) -> "Value":  # other + self
        return self + other

    def __sub__(self, other: Union["Value", Number]) -> "Value":  # self - other
        return self + (-other)

    def __rsub__(self, other: Union["Value", Number]) -> "Value":  # other - self
        return other + (-self)

    def __rmul__(self, other: Union["Value", Number]) -> "Value":  # other * self
        return self * other

    def __truediv__(self, other: Union["Value", Number]) -> "Value":  # self / other
        return self * other**-1

    def __rtruediv__(self, other: Union["Value", Number]) -> "Value":  # other / self
        return other * self**-1

    def __repr__(self) -> str:
        return f"Value(data={self.data}, grad={self.grad})"


def as_value(x: Union[Value, Number]) -> Value:
    return x if isinstance(x, Value) else Value(x)


# Stateless op singletons for convenience/reuse
ADD = Add()
MUL = Mul()
RELU = ReLU()
