SELECT CAST(event_time AS DATE) AS date
, min(ts)
, max(ts)
from public.orderbook 
where ts > 1787201999069
group by 1
order by 1