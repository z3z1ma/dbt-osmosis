{{ config(alias='physical_accounts') }}
select 1::INTEGER as id, 2::BIGINT as "QuotedName", 3::SMALLINT as "[id]", 4::INTEGER as "`id`", 5::VARCHAR as """id""", 6::INTEGER as "ÄID", 7::VARCHAR as "äID"
