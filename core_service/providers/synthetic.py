"""Поставщик поверх синтетического каталога: тот же контракт, что у внешнего шлюза."""
from __future__ import annotations

from sqlalchemy import select

from core_service.cities import normalize_city
from core_service.db import Hotel, Sessions, Tour
from core_service.providers.base import OfferData, OfferGone, OfferQuery
from core_service.services import optimizer as opt


class SyntheticProvider:
    name = "synthetic"

    def __init__(self, sessions: Sessions) -> None:
        self._sessions = sessions

    @staticmethod
    def _offer(tour: Tour, hotel: Hotel, query: OfferQuery) -> OfferData:
        return OfferData(
            external_id=str(tour.id), title=tour.title, hotel=hotel.name, stars=hotel.stars, rating=hotel.rating,
            meal=hotel.meal, origin=tour.origin or query.origin, destination=tour.destination,
            start_date=tour.start_date.isoformat(), nights=tour.nights, price=opt.tour_total(tour, query.party),
            operator="Демо-туроператор", included=["перелёт", "проживание"], night_flight=tour.night_flight,
            baggage=None, price_status="synthetic",
        )

    async def search(self, query: OfferQuery) -> tuple[list[OfferData], bool]:
        origin, destination = normalize_city(query.origin), normalize_city(query.destination)
        if origin is None or destination is None:
            return [], True
        async with self._sessions() as db:
            rows = (await db.execute(
                select(Tour, Hotel).join(Hotel, Tour.hotel_id == Hotel.id).where(
                    Tour.kind == "package", Tour.origin == origin, Tour.destination == destination,
                    Tour.nights == query.nights, Tour.start_date >= query.date_from, Tour.start_date <= query.date_to,
                    Tour.seats_left >= query.party.seats,
                )
            )).all()
        return [self._offer(tour, hotel, query) for tour, hotel in rows], True

    async def recheck(self, query: OfferQuery, offer: OfferData) -> OfferData:
        async with self._sessions() as db:
            row = (await db.execute(
                select(Tour, Hotel).join(Hotel, Tour.hotel_id == Hotel.id).where(Tour.id == int(offer.external_id))
            )).first()
        if row is None or row[0].seats_left < query.party.seats:
            raise OfferGone(offer.external_id)
        return self._offer(row[0], row[1], query)
