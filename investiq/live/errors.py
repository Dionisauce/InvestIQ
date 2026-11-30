"""Errors raised by broker adapters. The trading loop only needs to tell "retry later" from "this order is refused"."""


class BrokerError(Exception):
    """Base class for every broker adapter error."""


class OrderRejected(BrokerError):
    """The broker refused the request (HTTP 4xx other than 429). Retrying the same request cannot help."""


class RateLimited(BrokerError):
    """HTTP 429 that persisted after every retry."""


class BrokerUnavailable(BrokerError):
    """HTTP 5xx, timeout or connection error that persisted after every retry."""


class LiveTradingRefused(BrokerError):
    """Live mode was requested but the safety gate (confirmation flag, keys, risk limits) is not satisfied."""
