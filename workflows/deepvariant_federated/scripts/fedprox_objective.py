"""TensorFlow FedProx objective term used by the pinned DeepVariant patch."""

from __future__ import annotations

import math

import tensorflow as tf


def proximal_penalty(current_variables, round_start_variables, mu: float):
    """Return ``mu/2 * ||w - w_t||²`` without mutating immutable ``w_t``."""
    coefficient = float(mu)
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("FedProx mu must be finite and nonnegative")
    if len(current_variables) != len(round_start_variables):
        raise ValueError("current and round-start FedProx variable lists differ")
    if not current_variables:
        raise ValueError("FedProx requires at least one federated variable")
    if coefficient == 0:
        return tf.zeros([], dtype=current_variables[0].dtype)
    terms = []
    for current, initial in zip(current_variables, round_start_variables):
        if current.shape != initial.shape or current.dtype != initial.dtype:
            raise ValueError("current and round-start FedProx variables are incompatible")
        terms.append(tf.reduce_sum(tf.square(current - initial)))
    return tf.cast(coefficient / 2.0, terms[0].dtype) * tf.add_n(terms)
