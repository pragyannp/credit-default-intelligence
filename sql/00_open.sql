-- The two original files are read where they are. Nothing is imported and nothing is copied.
create or replace view applications as
select * from read_csv(getvariable('applications'), nullstr = ['', 'XNA'], sample_size = 100000);

create or replace view earlier as
select * from read_csv(getvariable('earlier'), nullstr = ['', 'XNA', 'XAP'], sample_size = 200000);
