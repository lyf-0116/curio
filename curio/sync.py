# curio/sync.py
#
# Implementation of common task synchronization primitives such as
# events, locks, semaphores, and condition variables. These primitives
# are only safe to use within Curio--they are not thread safe
# unless otherwise indicated.
#
# The general implementation strategy is based on task scheduling.
# For example, if a task needs to wait on a lock, it goes to sleep on
# a queue.  When a task releases a lock, it wakes a sleeping task.
# Task scheduling is provided by the SchedFIFO and SchedBarrier classes in sched.py

__all__ = ['Event', 'UniversalEvent', 'Lock', 'RLock', 'Semaphore', 'Condition', 'Result', 'UniversalResult' ]

# -- Standard library

import threading
from concurrent.futures import Future
import asyncio

# -- Curio

from .sched import SchedFIFO, SchedBarrier
from . import workers
from .task import current_task
from .meta import awaitable, asyncioable, iscoroutinefunction
from . import thread
from .traps import _future_wait

class Event(object):

    def __init__(self):
        self._set = False
        self._generation = 0
        self._waiting = SchedBarrier()

    def __repr__(self):
        res = super().__repr__()
        extra = 'set' if self._set else 'unset'
        return f'<{res[1:-1]} [{extra},waiters:{len(self._waiting)}]>'

    def is_set(self):
        return self._set

    def clear(self):
        self._set = False

    async def wait(self):
        generation = self._generation
        while not self._set and generation == self._generation:
            await self._waiting.suspend('EVENT_WAIT')

    async def set(self):
        self._set = True
        self._generation += 1
        await self._waiting.wake()

class UniversalEvent(object):
    '''
    An event that's safe to use from Curio and threads.
    '''
    def __init__(self):
        self._set = False
        self._lock = threading.Lock()
        self._waiting = set()

    def __repr__(self):
        res = super().__repr__()
        extra = 'set' if self._set else 'unset'
        return f'<{res[1:-1]} [{extra}]>'

    def is_set(self):
        return self._set

    def clear(self):
        with self._lock:
            self._set = False

    def wait(self):
        with self._lock:
            if self._set:
                return
            fut = Future()
            self._waiting.add(fut)
        try:
            fut.result()
        finally:
            self._waiting.discard(fut)

    @awaitable(wait)
    async def wait(self):
        with self._lock:
            if self._set:
                return
            fut = Future()
            self._waiting.add(fut)
        try:
            await _future_wait(fut)
        finally:
            self._waiting.discard(fut)

    @asyncioable(wait)
    async def wait(self):
        with self._lock:
            if self._set:
                return
            fut = Future()
            self._waiting.add(fut)
        try:
            await asyncio.wrap_future(fut)
        finally:
            self._waiting.discard(fut)

    def _unblock_waiters(self):
        # Caution: Should only be called with self._lock held.
        now_waiting, self._waiting = self._waiting, set()
        for fut in now_waiting:
            if not fut.done():
                fut.set_result(True)
            
    def set(self):
        with self._lock:
            if self._set:
                return
            self._set = True
            self._unblock_waiters()

    @awaitable(set)
    async def set(self):
        with self._lock:
            if self._set:
                return
            self._set = True
            self._unblock_waiters()        

    @asyncioable(set)
    async def set(self):
        with self._lock:
            if self._set:
                return
            self._set = True
            self._unblock_waiters()                

# Base class for all synchronization primitives that operate as context managers.

class _LockBase(object):

    async def __aenter__(self):
        await self.acquire()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.release()

    def __enter__(self):
        return thread.AWAIT(self.__aenter__())

    def __exit__(self, *args):
        return thread.AWAIT(self.__aexit__(*args))

class Lock(_LockBase):

    def __init__(self):
        self._acquired = False
        self._owner = None
        self._waiting = SchedFIFO()

    def __repr__(self):
        res = super().__repr__()
        extra = 'locked' if self.locked() else 'unlocked'
        return f'<{res[1:-1]} [{extra},waiters:{len(self._waiting)}]>'

    async def acquire(self):
        me = await current_task()
        if self._acquired:
            await self._waiting.suspend('LOCK_ACQUIRE')
        self._acquired = True
        self._owner = me
        me._owned_locks.add(self)
        return True

    async def release(self):
        assert self._acquired, 'Lock not acquired'
        await self._release_owner(self._owner)

    async def _release_owner(self, owner):
        if self._owner is not owner:
            return
        if owner is not None:
            owner._owned_locks.discard(self)
        if self._waiting:
            self._owner = self._waiting.peek()
            if self._owner is not None:
                self._owner._owned_locks.add(self)
            await self._waiting.wake()
        else:
            self._owner = None
            self._acquired = False

    def locked(self):
        return self._acquired

class RLock(_LockBase):

    def __init__(self):
        self._lock = Lock()
        self._owner = None
        self._count = 0

    def __repr__(self):
        res = super().__repr__()
        extra = 'locked' if self.locked() else 'unlocked'
        return f'<{res[1:-1]} [{extra},recursion:{self._count}]>'

    async def acquire(self):

        me = await current_task()

        if self._owner is not me:
            await self._lock.acquire()
            me._owned_locks.discard(self._lock)
            self._owner = me
            me._owned_locks.add(self)

        self._count += 1
        return True

    async def release(self):
        if not self.locked():
            raise RuntimeError('RLock is not locked')
        if not await current_task() is self._owner:
            raise RuntimeError('RLock can only be released by the owner')
        self._count -= 1
        if self._count == 0:
            self._owner._owned_locks.discard(self)
            await self._lock.release()
            self._owner = None

    async def _release_owner(self, task):
        if self._owner is task:
            self._count = 0
            self._owner = None
            await self._lock.release()

    def locked(self):
        return self._count > 0


class Semaphore(_LockBase):

    def __init__(self, value=1):
        self._value = value
        self._waiting = SchedFIFO()

    def __repr__(self):
        res = super().__repr__()
        extra = 'locked' if self.locked() else 'unlocked'
        return f'<{res[1:-1]} [{extra},value:{self._value},waiters:{len(self._waiting)}]>'

    @property
    def value(self):
        return self._value

    async def acquire(self):
        while self._value <= 0:
            await self._waiting.suspend('SEMA_ACQUIRE')
        self._value -= 1
        return True

    async def release(self):
        self._value += 1
        if self._waiting:
            await self._waiting.wake()

    def locked(self):
        return self._value == 0


class Condition(_LockBase):

    def __init__(self, lock=None):
        if lock is None:
            self._lock = Lock()
        else:
            self._lock = lock
        self._waiting = SchedFIFO()

    def __repr__(self):
        res = super().__repr__()
        extra = 'locked' if self.locked() else 'unlocked'
        return f'<{res[1:-1]} [{extra},waiters:{len(self._waiting)}]>'

    def locked(self):
        return self._lock.locked()

    async def acquire(self):
        await self._lock.acquire()

    async def release(self):
        await self._lock.release()

    async def wait(self):
        if not self.locked():
            raise RuntimeError("Can't wait on unacquired lock")
        await self.release()
        try:
            await self._waiting.suspend('COND_WAIT')
        finally:
            await self.acquire()

    async def wait_for(self, predicate):
        while True:
            result = predicate()
            if result:
                return result
            await self.wait()

    async def notify(self, n=1):
        if not self.locked():
            raise RuntimeError("Can't notify on unacquired lock")
        await self._waiting.wake(n)

    async def notify_all(self):
        await self.notify(len(self._waiting))

class Result:
    def __init__(self):
        self._evt = Event()
        self._value = None
        self._exc = None

    def __repr__(self):
        res = super().__repr__()        
        if self._evt.is_set():
            return f'<{res[1:-1]}, value={self._value!r}, exc={self._exc!r}>'
        else:
            return f'<{res[1:-1]}, not set>'
        
        status = "set" if self.is_set() else "not set"
        return f'<Result status={status}>'
    
    def is_set(self):
        return self._evt.is_set()

    async def unwrap(self):
        await self._evt.wait()
        if self._exc:
            raise self._exc from None
        else:
            return self._value

    async def set_value(self, value):
        self._value = value
        await self._evt.set()
        
    async def set_exception(self, exc):
        self._exc = exc
        await self._evt.set()

class UniversalResult:
    
    def __init__(self):
        self._evt = UniversalEvent()
        self._value = None
        self._exc = None

    def __repr__(self):
        res = super().__repr__()
        if self._evt.is_set():
            return f'<{res[1:-1]}, value={self._value!r}, exc={self._exc!r}>'
        else:
            return f'<{res[1:-1]}, not set>'

    def is_set(self):
        return self._evt.is_set()

    def _return_result(self):
        if self._exc:
            raise self._exc from None
        else:
            return self._value

    def unwrap(self):
        self._evt.wait()
        return self._return_result()

    @awaitable(unwrap)
    async def unwrap(self):
        await self._evt.wait()
        return self._return_result()

    def set_value(self, value):
        self._value = value
        self._evt.set()

    @awaitable(set_value)
    async def set_value(self, value):
        self._value = value
        await self._evt.set()

    def set_exception(self, exc):
        self._exc = exc
        self._evt.set()

    @awaitable(set_exception)
    async def set_exception(self, exc):
        self._exc = exc
        await self._evt.set()


