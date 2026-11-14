"""
Модуль наведенного вторичного источника излучения (SecondarySource),
разряжающего точки активации SecondaryActivationBuffer в ParticleBank.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from core.other.typing_definitions import Float, Index, ParticleSpecies
from core.particles.particles import ParticleBank
from core.physics.interaction_buffers import RNGContext, SecondaryActivationBuffer
from core.source.source_kernels import inject_secondary_sources_kernel
from core.source.sources import ParticleSource


class SecondarySource(ParticleSource):
    """
    Наведенный вторичный источник излучения, агрегирующий вторичные частицы
    в SecondaryActivationBuffer и разряжающий их в ParticleBank в порядке LIFO.
    """

    activation_buffer: SecondaryActivationBuffer
    stop_time: Float

    def __init__(
        self,
        activation_buffer: SecondaryActivationBuffer,
        stop_time: Float = Float(np.inf),
    ) -> None:
        self.activation_buffer = activation_buffer
        self.stop_time = Float(stop_time)

    @property
    def has_pending(self) -> bool:
        """True, если в SecondaryActivationBuffer есть невыгруженные вторичные частицы."""
        return self.activation_buffer.cursor_value > 0

    def replenish_bank(
        self,
        bank: ParticleBank,
        rng_ctx: RNGContext,
        start_slot_cursor: Index = Index(0),
        max_slots: Index = Index(-1),
    ) -> Tuple[Index, Index]:
        """
        Разряжает накопленные частицы SecondaryActivationBuffer в свободные слоты
        ParticleBank (не более max_slots слотов при max_slots >= 0).
        Возвращает кортеж (injected_count, next_slot_cursor).
        """
        count = self.activation_buffer.cursor_value
        if count <= 0 or max_slots == Index(0):
            return Index(0), start_slot_cursor
        safe_count = min(count, self.activation_buffer.capacity)
        if np.any(self.activation_buffer.species[:safe_count] != ParticleSpecies.PHOTON):
            raise ValueError(
                "В SecondaryActivationBuffer обнаружены вторичные частицы неподдерживаемого "
                "типа (допустимы только фотоны ParticleSpecies.PHOTON)."
            )
        return inject_secondary_sources_kernel(
            bank=bank,
            act_buffer=self.activation_buffer,
            stop_time=self.stop_time,
            rng_ctx=rng_ctx,
            max_particles=max_slots,
            start_slot_cursor=start_slot_cursor,
        )


__all__ = ["SecondarySource"]
