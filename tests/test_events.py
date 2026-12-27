from typing import List

from denoisy_image.domain.events import NullTrainingEventPublisher, TrainingEvent
from denoisy_image.infrastructure.events import SynchronousTrainingEventPublisher


class DummyListener:
    def __init__(self) -> None:
        self.events: List[TrainingEvent] = []

    def handle(self, event: TrainingEvent) -> None:
        self.events.append(event)


def test_synchronous_publisher_notifies_all_listeners() -> None:
    publisher = SynchronousTrainingEventPublisher()
    listener_one = DummyListener()
    listener_two = DummyListener()
    publisher.subscribe(listener_one)
    publisher.subscribe(listener_two)

    event = TrainingEvent(name="epoch_completed", epoch=1)
    publisher.publish(event)

    assert listener_one.events == [event]
    assert listener_two.events == [event]
    assert list(publisher.listeners()) == [listener_one, listener_two]


def test_null_publisher_swallows_events() -> None:
    publisher = NullTrainingEventPublisher()
    listener = DummyListener()
    publisher.subscribe(listener)
    publisher.publish(TrainingEvent(name="noop"))

    assert listener.events == []
    assert list(publisher.listeners()) == []
