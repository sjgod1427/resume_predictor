"""
FastAPI Backend for Resume Category Predictor & Job Matcher
Vercel serverless deployment (no sentence-transformers due to size limits)
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import numpy as np
import joblib
import os
import re
import io

app = FastAPI(
    title="Resume Predictor & Job Matcher API",
    description="API for resume category prediction and job matching",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global storage
MODEL_DIR = os.path.dirname(__file__)
models = {}

# ============== SKILLS DATABASE ==============
SKILLS_DATABASE = {
    # Programming Languages
    'python', 'java', 'javascript', 'typescript', 'c', 'c++', 'c#', 'ruby', 'php', 'swift',
    'kotlin', 'golang', 'go', 'rust', 'scala', 'r', 'matlab', 'perl', 'bash', 'shell',
    'powershell', 'sql', 'html', 'css', 'sass', 'scss', 'less', 'objective-c', 'dart',
    'lua', 'haskell', 'clojure', 'elixir', 'erlang', 'f#', 'groovy', 'julia', 'cobol',
    'fortran', 'assembly', 'vba', 'apex', 'solidity', 'vyper', 'move', 'cairo',
    'coffeescript', 'elm', 'purescript', 'ocaml', 'nim', 'zig', 'crystal', 'v',

    # Frontend
    'react', 'reactjs', 'react.js', 'angular', 'angularjs', 'vue', 'vuejs', 'vue.js',
    'svelte', 'sveltekit', 'nextjs', 'next.js', 'nuxt', 'nuxtjs', 'gatsby', 'remix',
    'astro', 'qwik', 'solid', 'solidjs', 'preact', 'inferno', 'mithril', 'backbone',
    'ember', 'emberjs', 'alpinejs', 'htmx', 'stimulus', 'lit', 'stencil',
    'jquery', 'bootstrap', 'tailwind', 'tailwindcss', 'material-ui', 'mui', 'chakra',
    'chakra-ui', 'ant design', 'antd', 'semantic ui', 'bulma', 'foundation', 'uikit',
    'primeng', 'primereact', 'vuetify', 'quasar', 'element-ui', 'naive-ui', 'headless ui',
    'radix', 'shadcn', 'daisyui', 'flowbite', 'mantine',
    'redux', 'mobx', 'zustand', 'recoil', 'jotai', 'valtio', 'pinia', 'vuex', 'ngrx',
    'xstate', 'effector', 'akita',
    'webpack', 'vite', 'rollup', 'parcel', 'esbuild', 'swc', 'turbopack', 'snowpack',
    'gulp', 'grunt', 'browserify', 'babel', 'postcss',
    'frontend', 'front-end', 'front end', 'frontend development', 'front-end development',
    'ui development', 'client-side', 'client side', 'spa', 'single page application',
    'progressive web app', 'pwa', 'responsive design', 'responsive web design',
    'cross-browser', 'web components', 'shadow dom', 'virtual dom',

    # Backend
    'nodejs', 'node', 'node.js', 'express', 'expressjs', 'express.js', 'nestjs', 'nest.js',
    'fastify', 'koa', 'hapi', 'restify', 'adonis', 'adonisjs', 'feathers', 'feathersjs',
    'loopback', 'sails', 'sailsjs', 'meteor', 'meteorjs',
    'django', 'flask', 'fastapi', 'tornado', 'pyramid', 'bottle', 'falcon', 'starlette',
    'sanic', 'aiohttp', 'cherrypy', 'web2py', 'turbogears', 'quart',
    'spring', 'springboot', 'spring boot', 'spring mvc', 'spring cloud', 'hibernate',
    'jpa', 'struts', 'jsf', 'javaee', 'java ee', 'jakarta ee', 'quarkus', 'micronaut',
    'dropwizard', 'vert.x', 'vertx', 'play framework', 'grails', 'vaadin',
    'dotnet', '.net', 'asp.net', 'aspnet', '.net core', 'dotnet core', 'entity framework',
    'ef core', 'blazor', 'signalr', 'wcf', 'webapi', 'web api',
    'rails', 'ruby on rails', 'sinatra', 'hanami', 'grape', 'padrino',
    'laravel', 'symfony', 'codeigniter', 'yii', 'cakephp', 'zend', 'laminas', 'slim',
    'phalcon', 'drupal', 'wordpress', 'magento', 'prestashop', 'opencart',
    'gin', 'fiber', 'echo', 'beego', 'chi', 'gorilla', 'buffalo', 'revel',
    'actix', 'actix-web', 'rocket', 'warp', 'axum', 'tide',
    'backend', 'back-end', 'back end', 'backend development', 'back-end development',
    'backend programming', 'server-side', 'server side', 'server development',
    'api development', 'web server', 'application server',

    # Mobile
    'android', 'ios', 'react native', 'flutter', 'xamarin', 'ionic', 'cordova',
    'phonegap', 'swiftui', 'uikit', 'jetpack compose', 'kotlin multiplatform', 'kmp',
    'capacitor', 'nativescript', 'expo', 'maui', '.net maui',
    'mobile', 'mobile development', 'mobile app', 'mobile application',
    'cross-platform', 'hybrid app', 'native app', 'app development',

    # Data & ML
    'tensorflow', 'pytorch', 'keras', 'scikit-learn', 'sklearn', 'xgboost', 'lightgbm',
    'catboost', 'caffe', 'mxnet', 'theano', 'jax', 'flax', 'paddlepaddle',
    'pandas', 'numpy', 'scipy', 'polars', 'dask', 'vaex', 'modin', 'cudf', 'rapids',
    'nltk', 'spacy', 'gensim', 'transformers', 'huggingface', 'bert', 'gpt', 'llm',
    'langchain', 'llamaindex', 'openai', 'anthropic', 'cohere', 'sentence-transformers',
    'opencv', 'pillow', 'torchvision', 'detectron', 'yolo', 'mediapipe',
    'spark', 'pyspark', 'hadoop', 'hive', 'pig', 'presto', 'trino', 'impala',
    'flink', 'beam', 'storm', 'samza', 'nifi',
    'kafka', 'airflow', 'luigi', 'prefect', 'dagster', 'mlflow', 'kubeflow', 'metaflow',
    'dbt', 'fivetran', 'stitch', 'airbyte', 'debezium',
    'mlops', 'sagemaker', 'vertex ai', 'azure ml', 'databricks', 'domino', 'datarobot',
    'h2o', 'ray', 'seldon', 'bentoml', 'onnx', 'triton',
    'machine learning', 'deep learning', 'nlp', 'natural language processing',
    'computer vision', 'neural networks', 'neural network', 'ai', 'artificial intelligence',
    'data science', 'data analysis', 'data analytics', 'data mining', 'data modeling',
    'predictive modeling', 'statistical analysis', 'statistics', 'regression',
    'classification', 'clustering', 'reinforcement learning', 'supervised learning',
    'unsupervised learning', 'feature engineering', 'model training', 'model deployment',
    'a/b testing', 'experimentation', 'recommendation systems', 'recommender systems',

    # Databases
    'mysql', 'postgresql', 'postgres', 'oracle', 'sqlserver', 'sql server', 'mssql',
    'sqlite', 'mariadb', 'db2', 'cockroachdb', 'tidb', 'vitess', 'yugabyte',
    'supabase', 'planetscale', 'neon',
    'mongodb', 'couchdb', 'couchbase', 'documentdb', 'cosmosdb', 'firestore',
    'fauna', 'faunadb', 'ravendb',
    'redis', 'memcached', 'etcd', 'consul', 'hazelcast', 'aerospike',
    'cassandra', 'hbase', 'scylla', 'bigtable',
    'neo4j', 'neptune', 'arangodb', 'dgraph', 'tigergraph', 'janusgraph',
    'influxdb', 'timescaledb', 'questdb', 'clickhouse', 'druid',
    'elasticsearch', 'opensearch', 'solr', 'algolia', 'meilisearch', 'typesense',
    'pinecone', 'weaviate', 'milvus', 'qdrant', 'chroma', 'pgvector',
    'graphql', 'prisma', 'sequelize', 'typeorm', 'sqlalchemy', 'peewee', 'tortoise',
    'knex', 'objection', 'bookshelf', 'mongoose', 'mongoengine',
    'database', 'databases', 'database management', 'data management', 'sql database',
    'nosql', 'relational database', 'rdbms', 'data storage', 'database design',
    'database administration', 'dba', 'schema design', 'indexing',
    'query optimization', 'stored procedures', 'triggers', 'views', 'transactions',

    # Cloud & Infrastructure
    'aws', 'amazon web services', 'azure', 'microsoft azure', 'gcp', 'google cloud',
    'google cloud platform', 'digitalocean', 'linode', 'vultr', 'hetzner',
    'oracle cloud', 'ibm cloud', 'alibaba cloud', 'cloudflare',
    'ec2', 's3', 'lambda', 'rds', 'dynamodb', 'sqs', 'sns', 'kinesis', 'redshift',
    'athena', 'glue', 'emr', 'ecs', 'eks', 'fargate', 'cloudfront', 'route53',
    'api gateway', 'cloudwatch', 'cloudformation', 'cdk', 'sam', 'amplify',
    'cognito', 'iam', 'secrets manager', 'parameter store', 'step functions',
    'azure functions', 'azure devops', 'azure ad', 'azure storage', 'azure sql',
    'cosmos db', 'azure kubernetes', 'aks', 'azure container', 'app service',
    'compute engine', 'cloud functions', 'cloud run', 'gke', 'bigquery',
    'cloud storage', 'pubsub', 'dataflow', 'cloud sql',
    'docker', 'kubernetes', 'k8s', 'openshift', 'rancher', 'nomad', 'swarm',
    'podman', 'containerd', 'cri-o', 'helm', 'kustomize', 'argocd', 'flux',
    'istio', 'linkerd', 'envoy', 'vault',
    'terraform', 'pulumi', 'ansible', 'puppet', 'chef', 'saltstack',
    'jenkins', 'github actions', 'gitlab ci', 'circleci', 'travis ci', 'teamcity',
    'bamboo', 'azure pipelines', 'bitbucket pipelines', 'drone', 'concourse',
    'tekton', 'spinnaker', 'harness', 'codefresh', 'buildkite',
    'ci/cd', 'cicd', 'continuous integration', 'continuous deployment', 'continuous delivery',
    'prometheus', 'grafana', 'datadog', 'newrelic', 'new relic', 'splunk', 'elk',
    'elastic stack', 'kibana', 'logstash', 'fluentd', 'fluent bit', 'loki',
    'jaeger', 'zipkin', 'opentelemetry', 'otel', 'sentry', 'pagerduty', 'opsgenie',
    'nagios', 'zabbix', 'icinga', 'dynatrace', 'appdynamics', 'instana',
    'cloud', 'cloud computing', 'cloud platform', 'cloud services', 'cloud infrastructure',
    'cloud native', 'cloud architecture', 'hybrid cloud', 'multi-cloud',
    'infrastructure', 'infrastructure as code', 'iac', 'devops', 'dev ops',
    'site reliability', 'sre', 'platform engineering', 'deployment', 'provisioning',
    'container', 'containerization', 'orchestration', 'scaling', 'auto scaling',
    'load balancing', 'high availability', 'disaster recovery', 'fault tolerance',

    # Version Control
    'git', 'github', 'gitlab', 'bitbucket', 'svn', 'subversion', 'mercurial',
    'perforce', 'azure repos', 'aws codecommit',
    'version control', 'source control', 'git version control', 'vcs',
    'branching', 'merging', 'pull requests', 'code review', 'gitflow', 'trunk based',

    # APIs & Protocols
    'rest', 'restful', 'rest api', 'restful api', 'api', 'apis', 'web api',
    'grpc', 'protobuf', 'websocket', 'websockets', 'socket.io',
    'soap', 'xml-rpc', 'json-rpc', 'rpc',
    'oauth', 'oauth2', 'openid', 'openid connect', 'oidc', 'jwt', 'json web token',
    'saml', 'ldap', 'sso', 'single sign-on',
    'openapi', 'swagger', 'api documentation', 'postman', 'insomnia',
    'http', 'https', 'http/2', 'http/3', 'quic', 'tcp', 'udp', 'mqtt', 'amqp',
    'api development', 'api design', 'api integration', 'web services', 'microservices api',

    # Testing
    'jest', 'mocha', 'chai', 'jasmine', 'ava', 'vitest', 'tap',
    'pytest', 'unittest', 'nose', 'doctest',
    'junit', 'testng', 'mockito', 'powermock',
    'rspec', 'minitest', 'phpunit', 'pest',
    'xunit', 'nunit', 'mstest',
    'go test', 'ginkgo',
    'selenium', 'cypress', 'playwright', 'puppeteer', 'webdriver',
    'testcafe', 'nightwatch', 'protractor', 'appium', 'detox',
    'cucumber', 'behave', 'specflow', 'karate',
    'rest assured', 'supertest', 'httpx', 'requests',
    'jmeter', 'gatling', 'locust', 'k6', 'artillery', 'vegeta', 'wrk',
    'sonarqube', 'sonar', 'codeclimate', 'coveralls', 'codecov',
    'testing', 'unit testing', 'integration testing', 'e2e testing', 'end-to-end testing',
    'functional testing', 'regression testing', 'smoke testing', 'load testing',
    'performance testing', 'stress testing', 'security testing', 'penetration testing',
    'test automation', 'automated testing', 'manual testing', 'qa', 'quality assurance',
    'tdd', 'test driven development', 'bdd', 'behavior driven development',
    'test cases', 'test plans', 'test coverage', 'code coverage', 'mocking', 'stubbing',

    # Operating Systems & Servers
    'linux', 'ubuntu', 'debian', 'centos', 'rhel', 'red hat', 'fedora', 'arch',
    'alpine', 'amazon linux', 'suse', 'opensuse',
    'unix', 'freebsd', 'openbsd',
    'windows', 'windows server', 'active directory',
    'macos', 'mac os',
    'nginx', 'apache', 'httpd', 'iis', 'caddy', 'traefik', 'haproxy',
    'tomcat', 'jetty', 'wildfly', 'jboss', 'weblogic', 'websphere',

    # Security
    'security', 'cybersecurity', 'infosec', 'information security', 'appsec',
    'application security', 'network security', 'cloud security', 'devsecops',
    'pentest', 'ethical hacking', 'vulnerability assessment',
    'owasp', 'owasp top 10', 'cve', 'cvss',
    'encryption', 'cryptography', 'hashing', 'ssl', 'tls', 'certificates',
    'firewall', 'waf', 'web application firewall', 'ids', 'ips', 'intrusion detection',
    'vpn', 'zero trust', 'identity management', 'access control', 'rbac', 'abac',
    'siem', 'soc', 'security operations', 'incident response', 'threat modeling',
    'compliance', 'gdpr', 'hipaa', 'pci', 'pci-dss', 'sox', 'iso 27001', 'soc2',
    'nist', 'cis', 'security audit', 'risk assessment', 'security architecture',
    'malware analysis', 'forensics', 'reverse engineering',
    'burp suite', 'metasploit', 'nmap', 'wireshark', 'kali',

    # Project Management
    'agile', 'scrum', 'kanban', 'lean', 'waterfall', 'prince2', 'safe',
    'agile methodology', 'scrum methodology', 'agile development',
    'sprint', 'sprint planning', 'retrospective', 'daily standup', 'backlog',
    'user stories', 'acceptance criteria', 'definition of done',
    'project management', 'program management', 'portfolio management',
    'stakeholder management', 'risk management', 'change management',
    'sdlc', 'software development lifecycle',

    # Design & UX
    'figma', 'sketch', 'adobe xd', 'invision', 'zeplin', 'framer',
    'photoshop', 'illustrator', 'after effects', 'premiere', 'lightroom',
    'canva', 'miro', 'whimsical', 'lucidchart', 'draw.io', 'balsamiq',
    'ui', 'ux', 'ui/ux', 'ux/ui', 'user interface', 'user experience',
    'ui design', 'ux design', 'product design', 'visual design', 'graphic design',
    'interaction design', 'information architecture', 'wireframing', 'prototyping',
    'user research', 'usability testing', 'heuristic evaluation',
    'design systems', 'component library', 'style guide', 'design tokens',
    'accessibility', 'wcag', 'a11y', 'inclusive design',
    'responsive design', 'mobile first', 'adaptive design',

    # Tools
    'jira', 'confluence', 'trello', 'asana', 'monday', 'clickup', 'linear',
    'notion', 'coda', 'airtable', 'basecamp', 'wrike', 'smartsheet',
    'slack', 'teams', 'microsoft teams', 'discord', 'zoom', 'google meet',
    'vs code', 'vscode', 'visual studio', 'intellij', 'pycharm', 'webstorm',
    'eclipse', 'netbeans', 'xcode', 'android studio', 'sublime', 'atom', 'vim', 'neovim', 'emacs',

    # Soft Skills
    'communication', 'written communication', 'verbal communication', 'presentation',
    'public speaking', 'storytelling', 'documentation', 'technical writing',
    'leadership', 'team leadership', 'people management', 'mentoring', 'coaching',
    'teamwork', 'team collaboration', 'collaboration', 'cross-functional',
    'problem solving', 'analytical', 'analytical thinking', 'critical thinking',
    'decision making', 'strategic thinking', 'systems thinking',
    'time management', 'prioritization', 'organization', 'multitasking',
    'adaptability', 'flexibility', 'resilience', 'growth mindset',
    'creativity', 'innovation', 'initiative', 'proactive',
    'attention to detail', 'accuracy', 'thoroughness',
    'negotiation', 'conflict resolution',
    'customer focus', 'customer service', 'client management',
    'emotional intelligence', 'empathy', 'active listening',
    'self-motivated', 'independent', 'autonomous', 'ownership',

    # Generic
    'programming', 'coding', 'software development', 'software engineering',
    'development', 'web development', 'application development', 'system design',
    'architecture', 'software architecture', 'system architecture', 'design patterns',
    'code review', 'debugging', 'troubleshooting', 'performance optimization',
    'scalability', 'reliability', 'maintainability', 'clean code', 'refactoring',
    'object oriented', 'oop', 'functional programming', 'reactive programming',
    'algorithms', 'data structures', 'complexity analysis', 'optimization',
    'distributed systems', 'concurrent programming', 'parallel programming',
    'event driven', 'message queue', 'pub/sub', 'cqrs', 'event sourcing',
    'domain driven design', 'ddd', 'hexagonal architecture', 'clean architecture',
    'solid principles', 'dry', 'kiss', 'yagni',

    # Roles
    'full stack', 'fullstack', 'full-stack', 'frontend developer', 'backend developer',
    'software engineer', 'software developer', 'web developer', 'mobile developer',
    'devops engineer', 'site reliability engineer', 'platform engineer',
    'data engineer', 'data scientist', 'data analyst', 'ml engineer', 'ai engineer',
    'cloud engineer', 'cloud architect', 'solutions architect', 'technical architect',
    'security engineer', 'security analyst', 'penetration tester',
    'qa engineer', 'test engineer', 'sdet', 'automation engineer',
    'product manager', 'project manager', 'engineering manager', 'tech lead',
    'technical lead', 'team lead', 'cto', 'vp engineering',
}

SKILL_ALIASES = {
    'frontend development': 'frontend', 'front-end development': 'frontend',
    'front end development': 'frontend', 'front end': 'frontend',
    'front-end': 'frontend', 'ui development': 'frontend',
    'client side': 'frontend', 'client-side': 'frontend',
    'backend development': 'backend', 'back-end development': 'backend',
    'back end development': 'backend', 'back end': 'backend',
    'back-end': 'backend', 'backend programming': 'backend',
    'server-side': 'backend', 'server side': 'backend',
    'database management': 'database', 'data management': 'database',
    'database administration': 'database', 'database design': 'database',
    'data storage': 'database', 'relational databases': 'database',
    'nosql databases': 'nosql',
    'cloud computing': 'cloud', 'cloud platform': 'cloud',
    'cloud platforms': 'cloud', 'cloud services': 'cloud',
    'cloud infrastructure': 'cloud', 'cloud architecture': 'cloud',
    'cloud technologies': 'cloud', 'cloud native': 'cloud',
    'amazon web services': 'aws', 'microsoft azure': 'azure',
    'google cloud platform': 'gcp',
    'version control': 'git', 'source control': 'git',
    'version control systems': 'git', 'source code management': 'git', 'scm': 'git',
    'api development': 'api', 'rest api': 'api', 'restful api': 'api',
    'restful apis': 'api', 'rest apis': 'api', 'web services': 'api',
    'web apis': 'api', 'api design': 'api', 'api integration': 'api',
    'software testing': 'testing', 'test driven development': 'tdd',
    'test-driven development': 'tdd', 'quality assurance': 'qa',
    'automated testing': 'testing', 'test automation': 'testing',
    'unit tests': 'unit testing', 'integration tests': 'integration testing',
    'end to end testing': 'e2e testing', 'end-to-end testing': 'e2e testing',
    'agile methodology': 'agile', 'agile methodologies': 'agile',
    'agile development': 'agile', 'agile practices': 'agile',
    'scrum methodology': 'scrum', 'scrum framework': 'scrum',
    'team collaboration': 'teamwork', 'team player': 'teamwork',
    'collaborative': 'teamwork', 'cross-functional collaboration': 'teamwork',
    'problem-solving': 'problem solving', 'problem-solving skills': 'problem solving',
    'analytical skills': 'analytical', 'analytical thinking': 'analytical',
    'critical thinking skills': 'critical thinking',
    'communication skills': 'communication', 'leadership skills': 'leadership',
    'team leadership': 'leadership',
    'mobile development': 'mobile', 'mobile app': 'mobile',
    'mobile apps': 'mobile', 'mobile application': 'mobile',
    'mobile applications': 'mobile', 'app development': 'mobile',
    'ios development': 'ios', 'android development': 'android',
    'devops practices': 'devops', 'devops engineering': 'devops',
    'ci cd': 'ci/cd', 'ci/cd pipelines': 'ci/cd',
    'continuous integration': 'ci/cd', 'continuous deployment': 'ci/cd',
    'continuous delivery': 'ci/cd', 'container orchestration': 'kubernetes',
    'containerization': 'docker', 'infrastructure as code': 'terraform',
    'javascript proficiency': 'javascript', 'python proficiency': 'python',
    'java proficiency': 'java', 'programming skills': 'programming',
    'coding skills': 'programming',
    'machine learning models': 'machine learning', 'ml models': 'machine learning',
    'deep learning models': 'deep learning', 'artificial intelligence': 'ai',
    'data science skills': 'data science', 'data analysis skills': 'data analysis',
    'nlp techniques': 'nlp', 'natural language processing': 'nlp',
    'computer vision techniques': 'computer vision',
    'information security': 'security', 'cybersecurity skills': 'cybersecurity',
    'application security': 'security', 'network security': 'security',
    'system design': 'architecture', 'software architecture': 'architecture',
    'system architecture': 'architecture',
    'microservices architecture': 'microservices',
    'distributed systems': 'architecture',
    'react.js': 'react', 'reactjs': 'react', 'vue.js': 'vue', 'vuejs': 'vue',
    'node.js': 'nodejs', 'express.js': 'express', 'next.js': 'nextjs',
    'nuxt.js': 'nuxt', 'spring boot': 'springboot',
    '.net core': 'dotnet', 'asp.net': 'dotnet',
}


def load_models():
    global models
    try:
        models['tfidf'] = joblib.load(os.path.join(MODEL_DIR, 'tfidf.joblib'))
        models['classifier'] = joblib.load(os.path.join(MODEL_DIR, 'classifier.joblib'))
        models['label_encoder'] = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.joblib'))
        models['categories'] = joblib.load(os.path.join(MODEL_DIR, 'categories.joblib'))
        print("ML models loaded!")
    except Exception as e:
        print(f"Error loading models: {e}")


load_models()


def clean_resume(text: str) -> str:
    clean_text = re.sub(r'http\S+\s?', ' ', text)
    clean_text = re.sub(r'RT|cc', ' ', clean_text)
    clean_text = re.sub(r'#\S+\s?', ' ', clean_text)
    clean_text = re.sub(r'@\S+', ' ', clean_text)
    clean_text = re.sub(r'[%s]' % re.escape(r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', clean_text)
    clean_text = re.sub(r'[^\x00-\x7f]', ' ', clean_text)
    clean_text = re.sub(r'\s+', ' ', clean_text)
    return clean_text.strip()


def extract_text_from_file(contents: bytes, filename: str) -> str:
    ext = os.path.splitext(filename)[1].lower()
    if ext == '.pdf':
        try:
            import pdfplumber
            with pdfplumber.open(io.BytesIO(contents)) as pdf:
                return ' '.join(page.extract_text() or '' for page in pdf.pages)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to extract PDF: {e}")
    elif ext == '.docx':
        try:
            from docx import Document
            doc = Document(io.BytesIO(contents))
            return ' '.join(p.text for p in doc.paragraphs)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to extract DOCX: {e}")
    else:
        return contents.decode('utf-8', errors='ignore')


def extract_skills(text: str) -> set:
    text_lower = text.lower()
    found_skills = set()
    for alias, canonical in SKILL_ALIASES.items():
        if re.search(r'\b' + re.escape(alias) + r'\b', text_lower):
            found_skills.add(canonical)
    for skill in SKILLS_DATABASE:
        if re.search(r'\b' + re.escape(skill) + r'\b', text_lower):
            canonical = SKILL_ALIASES.get(skill, skill)
            found_skills.add(canonical)
    return found_skills


def get_tfidf_similarity(text1: str, text2: str) -> float:
    """TF-IDF cosine similarity fallback (sentence-transformers too large for Vercel)."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        vect = TfidfVectorizer()
        tfidf = vect.fit_transform([clean_resume(text1), clean_resume(text2)])
        return float(cosine_similarity(tfidf[0], tfidf[1])[0][0])
    except Exception:
        return 0.0


def generate_recommendations(missing_skills: List[str], match_score: float) -> List[str]:
    recommendations = []
    if match_score >= 80:
        recommendations.append("Excellent match! Your resume aligns very well with this job.")
    elif match_score >= 60:
        recommendations.append("Good match! Consider highlighting your relevant experience more prominently.")
    elif match_score >= 40:
        recommendations.append("Moderate match. Focus on developing the missing skills to strengthen your application.")
    else:
        recommendations.append("This role requires significant skill development. Consider entry-level positions first.")

    if missing_skills:
        priority_skills = [s for s in missing_skills if s in ['python', 'java', 'javascript', 'react', 'aws', 'docker', 'kubernetes', 'sql']]
        if priority_skills:
            recommendations.append(f"High-priority skills to learn: {', '.join(priority_skills[:4])}")
        elif len(missing_skills) <= 3:
            recommendations.append(f"Skills to add: {', '.join(missing_skills)}")
        else:
            recommendations.append(f"Consider learning {len(missing_skills)} additional skills mentioned in the job description.")
    return recommendations


# ============== Response models ==============
class CategoryProbability(BaseModel):
    category: str
    probability: float
    percentage: str


class PredictionResponse(BaseModel):
    predicted_category: str
    confidence: float
    probabilities: List[CategoryProbability]
    top_5_categories: List[CategoryProbability]


class TextAnalysisRequest(BaseModel):
    text: str


class MatchRequest(BaseModel):
    resume: str
    job_description: str


class SemanticMatch(BaseModel):
    resume_skill: str
    job_skill: str
    similarity: float


class MatchResponse(BaseModel):
    match_score: float
    match_percentage: str
    matched_skills: List[str]
    missing_skills: List[str]
    semantic_matches: List[SemanticMatch]
    resume_skills: List[str]
    job_skills: List[str]
    recommendations: List[str]
    similarity_score: float


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    categories_count: int
    sentence_model_loaded: bool


# ============== Helpers ==============
def predict_with_probabilities(text: str) -> dict:
    if not models:
        raise HTTPException(status_code=503, detail="Models not loaded")

    cleaned_text = clean_resume(text)
    vectorized = models['tfidf'].transform([cleaned_text])
    vectorized_dense = vectorized.toarray()
    probabilities = models['classifier'].predict_proba(vectorized_dense)[0]

    temperature = 1.5
    smoothed_probs = np.exp(np.log(probabilities + 1e-10) / temperature)
    smoothed_probs = smoothed_probs / smoothed_probs.sum()

    categories = models['categories']
    prob_list = []
    for cat, prob in zip(categories, smoothed_probs):
        prob_list.append(CategoryProbability(
            category=cat,
            probability=round(float(prob), 4),
            percentage=f"{prob * 100:.2f}%"
        ))

    prob_list.sort(key=lambda x: x.probability, reverse=True)
    predicted_idx = np.argmax(smoothed_probs)

    return {
        "predicted_category": categories[predicted_idx],
        "confidence": round(float(smoothed_probs[predicted_idx]), 4),
        "probabilities": prob_list,
        "top_5_categories": prob_list[:5],
    }


# ============== Endpoints ==============
@app.get("/api")
async def root():
    return {
        "message": "Resume Predictor & Job Matcher API",
        "version": "2.1.0",
        "features": ["Category Prediction", "Job Matching"]
    }


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        models_loaded=bool(models),
        categories_count=len(models.get('categories', [])),
        sentence_model_loaded=False
    )


@app.get("/api/categories", response_model=List[str])
async def get_categories():
    if 'categories' not in models:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return models['categories']


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_from_file(file: UploadFile = File(...)):
    allowed_types = ['.pdf', '.docx', '.txt']
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in allowed_types:
        raise HTTPException(status_code=400, detail=f"Invalid file type. Allowed: {', '.join(allowed_types)}")
    try:
        contents = await file.read()
        text = extract_text_from_file(contents, file.filename)
        if not text.strip():
            raise HTTPException(status_code=400, detail="Could not extract text from file")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error: {str(e)}")
    return PredictionResponse(**predict_with_probabilities(text))


@app.post("/api/predict-text", response_model=PredictionResponse)
async def predict_from_text(request: TextAnalysisRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    return PredictionResponse(**predict_with_probabilities(request.text))


@app.post("/api/match", response_model=MatchResponse)
async def match_resume_to_job(request: MatchRequest):
    if not request.resume.strip():
        raise HTTPException(status_code=400, detail="Resume cannot be empty")
    if not request.job_description.strip():
        raise HTTPException(status_code=400, detail="Job description cannot be empty")

    resume_skills = extract_skills(request.resume)
    job_skills = extract_skills(request.job_description)

    matched_skills = resume_skills.intersection(job_skills)
    missing_skills = job_skills - resume_skills

    similarity = get_tfidf_similarity(request.resume, request.job_description) * 100

    exact_match_score = (len(matched_skills) / len(job_skills) * 100) if job_skills else 0
    match_score = (exact_match_score * 0.5) + (similarity * 0.5)

    recommendations = generate_recommendations(list(missing_skills), match_score)

    return MatchResponse(
        match_score=round(match_score, 1),
        match_percentage=f"{match_score:.1f}%",
        matched_skills=sorted(list(matched_skills)),
        missing_skills=sorted(list(missing_skills)),
        semantic_matches=[],
        resume_skills=sorted(list(resume_skills)),
        job_skills=sorted(list(job_skills)),
        recommendations=recommendations,
        similarity_score=round(similarity, 1)
    )
