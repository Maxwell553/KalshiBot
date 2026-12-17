"""Eligible, local-only weather rows for execution fault tests."""
from datetime import datetime, timedelta, timezone


def seed_weather(db):
    stamp = (datetime.now(timezone.utc)-timedelta(minutes=10)).replace(microsecond=0).isoformat()
    db.execute("""INSERT INTO station_mappings(
        target_key,series_ticker,city_name,icao_station,nws_grid_id,nws_grid_x,nws_grid_y,
        latitude,longitude,timezone,settlement_source,rules_excerpt,is_non_obvious_station,
        dst_lst_note,verified_at) VALUES
        ('KXHIGHNY','KXHIGHNY','New York','KNYC','OKX',33,37,40.78,-73.97,
         'America/New_York','CLI','rules',0,'LST',?)""", (stamp,))
    db.execute("""INSERT INTO nws_observations(station_icao,obs_time_utc,fetched_at,temp_f)
                  VALUES ('KNYC',?,?,42)""", (stamp,stamp))
    db.execute("""INSERT INTO open_meteo_runs(station_icao,model_id,init_time_utc,
        availability_time_utc,fetched_at,member_count,hourly_json)
        VALUES ('KNYC','ncep_gefs025',?,?,?,31,'{}')""", (stamp,stamp,stamp))
    db.executemany("""INSERT INTO open_meteo_daily_members(station_icao,model_id,init_time_utc,
        target_date_lst,member_index,min_temp_f,max_temp_f,hours_count)
        VALUES ('KNYC','ncep_gefs025',?,'2026-12-17',?,28,42,24)""",
        [(stamp, member) for member in range(31)])
    db.commit()
