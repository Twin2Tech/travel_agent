# Демонстрационный трейс

Запрос: «Найди туры в Сочи из Москвы с вылетом 20 января 2027 на 7 ночей и подскажи ориентир цены авиабилетов.»

Ответ сервиса занял 12,4 с. Найден тур «Уют Сочи», 114 310 ₽. Классификатор отнёс сообщение только к поиску тура, поэтому ориентир Aviasales в этом ходе не вызывался.

## Лог сервиса

```text
classifier_resolved   intents=['tour_search'] routes={'tours': 'read'} message_id=trace-demo-sochi-1
subagent_tool         domain=tours tool=offer_search ok=True
subagent_completed    domain=tours ok=True operation=read
pipeline_completed    domains=['tours'] duration_ms=12402 intents=['tour_search']
```

## Трейс Langfuse

Идентификатор: `1eab13a640e0c2e7b68686545101320e`

Локальный адрес: http://127.0.0.1:3000/project/zozh-estimators/traces/1eab13a640e0c2e7b68686545101320e

```text
assistant_request                  12.4 с
  context_fetch
    trip_get
    traveler_list
  classifier
    GigaChat-2-Max
  tours
    GigaChat-2-Max
    offer_search
    GigaChat-2-Max
  preference_review
  aggregator
    GigaChat-2-Max
  validator
```

Модель в трейсе: `GigaChat-2-Max:2.0.30.01`. Всего 25 наблюдений, из них 4 вызова модели и 3 вызова инструментов.
