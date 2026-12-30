-- 앱 DB(finguard)와 테스트/벤치마크 DB를 계정 권한 수준에서 분리합니다.
CREATE ROLE finguard_test LOGIN PASSWORD 'finguard_test_dev';
CREATE ROLE finguard_bench LOGIN PASSWORD 'finguard_bench_dev';

CREATE DATABASE finguard_test OWNER finguard_test;
CREATE DATABASE finguard_bench OWNER finguard_bench;

REVOKE ALL ON DATABASE finguard FROM PUBLIC;
GRANT ALL PRIVILEGES ON DATABASE finguard_test TO finguard_test;
GRANT ALL PRIVILEGES ON DATABASE finguard_bench TO finguard_bench;
