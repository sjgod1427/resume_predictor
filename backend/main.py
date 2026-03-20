"""
FastAPI Backend for Resume Category Predictor & Job Matcher
With Sentence-BERT for semantic similarity
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import numpy as np
import joblib
import os
import re
from sentence_transformers import SentenceTransformer, util

from utils import clean_resume, extract_text_from_file

# Initialize FastAPI app
app = FastAPI(
    title="Resume Predictor & Job Matcher API",
    description="API with Sentence-BERT semantic matching",
    version="2.1.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global storage
models = {}
sentence_model = None

# Expanded skills database with 500+ terms
SKILLS_DATABASE = {
    # ============== PROGRAMMING LANGUAGES ==============
    'python', 'java', 'javascript', 'typescript', 'c', 'c++', 'c#', 'ruby', 'php', 'swift',
    'kotlin', 'golang', 'go', 'rust', 'scala', 'r', 'matlab', 'perl', 'bash', 'shell',
    'powershell', 'sql', 'html', 'css', 'sass', 'scss', 'less', 'objective-c', 'dart',
    'lua', 'haskell', 'clojure', 'elixir', 'erlang', 'f#', 'groovy', 'julia', 'cobol',
    'fortran', 'assembly', 'vba', 'apex', 'solidity', 'vyper', 'move', 'cairo',
    'coffeescript', 'elm', 'purescript', 'ocaml', 'nim', 'zig', 'crystal', 'v',

    # ============== FRONTEND ==============
    # Frameworks & Libraries
    'react', 'reactjs', 'react.js', 'angular', 'angularjs', 'vue', 'vuejs', 'vue.js',
    'svelte', 'sveltekit', 'nextjs', 'next.js', 'nuxt', 'nuxtjs', 'gatsby', 'remix',
    'astro', 'qwik', 'solid', 'solidjs', 'preact', 'inferno', 'mithril', 'backbone',
    'ember', 'emberjs', 'alpinejs', 'htmx', 'stimulus', 'lit', 'stencil',
    # UI Libraries
    'jquery', 'bootstrap', 'tailwind', 'tailwindcss', 'material-ui', 'mui', 'chakra',
    'chakra-ui', 'ant design', 'antd', 'semantic ui', 'bulma', 'foundation', 'uikit',
    'primeng', 'primereact', 'vuetify', 'quasar', 'element-ui', 'naive-ui', 'headless ui',
    'radix', 'shadcn', 'daisyui', 'flowbite', 'mantine',
    # State Management
    'redux', 'mobx', 'zustand', 'recoil', 'jotai', 'valtio', 'pinia', 'vuex', 'ngrx',
    'xstate', 'effector', 'akita',
    # Build Tools
    'webpack', 'vite', 'rollup', 'parcel', 'esbuild', 'swc', 'turbopack', 'snowpack',
    'gulp', 'grunt', 'browserify', 'babel', 'postcss',
    # Generic Frontend Terms
    'frontend', 'front-end', 'front end', 'frontend development', 'front-end development',
    'ui development', 'client-side', 'client side', 'spa', 'single page application',
    'progressive web app', 'pwa', 'responsive design', 'responsive web design',
    'cross-browser', 'web components', 'shadow dom', 'virtual dom',

    # ============== BACKEND ==============
    # Node.js Ecosystem
    'nodejs', 'node', 'node.js', 'express', 'expressjs', 'express.js', 'nestjs', 'nest.js',
    'fastify', 'koa', 'hapi', 'restify', 'adonis', 'adonisjs', 'feathers', 'feathersjs',
    'loopback', 'sails', 'sailsjs', 'meteor', 'meteorjs',
    # Python Frameworks
    'django', 'flask', 'fastapi', 'tornado', 'pyramid', 'bottle', 'falcon', 'starlette',
    'sanic', 'aiohttp', 'cherrypy', 'web2py', 'turbogears', 'quart',
    # Java Frameworks
    'spring', 'springboot', 'spring boot', 'spring mvc', 'spring cloud', 'hibernate',
    'jpa', 'struts', 'jsf', 'javaee', 'java ee', 'jakarta ee', 'quarkus', 'micronaut',
    'dropwizard', 'vert.x', 'vertx', 'play framework', 'grails', 'vaadin',
    # .NET
    'dotnet', '.net', 'asp.net', 'aspnet', '.net core', 'dotnet core', 'entity framework',
    'ef core', 'blazor', 'signalr', 'wcf', 'webapi', 'web api',
    # Ruby
    'rails', 'ruby on rails', 'sinatra', 'hanami', 'grape', 'padrino',
    # PHP
    'laravel', 'symfony', 'codeigniter', 'yii', 'cakephp', 'zend', 'laminas', 'slim',
    'phalcon', 'drupal', 'wordpress', 'magento', 'prestashop', 'opencart',
    # Go
    'gin', 'fiber', 'echo', 'beego', 'chi', 'gorilla', 'buffalo', 'revel',
    # Rust
    'actix', 'actix-web', 'rocket', 'warp', 'axum', 'tide',
    # Generic Backend Terms
    'backend', 'back-end', 'back end', 'backend development', 'back-end development',
    'backend programming', 'server-side', 'server side', 'server development',
    'api development', 'web server', 'application server',

    # ============== MOBILE ==============
    'android', 'ios', 'react native', 'flutter', 'xamarin', 'ionic', 'cordova',
    'phonegap', 'swiftui', 'uikit', 'jetpack compose', 'kotlin multiplatform', 'kmp',
    'capacitor', 'nativescript', 'expo', 'maui', '.net maui',
    'mobile', 'mobile development', 'mobile app', 'mobile application',
    'cross-platform', 'hybrid app', 'native app', 'app development',

    # ============== DATA & MACHINE LEARNING ==============
    # ML Frameworks
    'tensorflow', 'pytorch', 'keras', 'scikit-learn', 'sklearn', 'xgboost', 'lightgbm',
    'catboost', 'caffe', 'mxnet', 'theano', 'jax', 'flax', 'paddlepaddle',
    # Data Processing
    'pandas', 'numpy', 'scipy', 'polars', 'dask', 'vaex', 'modin', 'cudf', 'rapids',
    # NLP
    'nltk', 'spacy', 'gensim', 'transformers', 'huggingface', 'bert', 'gpt', 'llm',
    'langchain', 'llamaindex', 'openai', 'anthropic', 'cohere', 'sentence-transformers',
    # Computer Vision
    'opencv', 'pillow', 'torchvision', 'detectron', 'yolo', 'mediapipe',
    # Big Data
    'spark', 'pyspark', 'hadoop', 'hive', 'pig', 'presto', 'trino', 'impala',
    'flink', 'beam', 'storm', 'samza', 'nifi',
    # Data Pipeline
    'kafka', 'airflow', 'luigi', 'prefect', 'dagster', 'mlflow', 'kubeflow', 'metaflow',
    'dbt', 'fivetran', 'stitch', 'airbyte', 'debezium',
    # ML Ops
    'mlops', 'sagemaker', 'vertex ai', 'azure ml', 'databricks', 'domino', 'datarobot',
    'h2o', 'ray', 'seldon', 'bentoml', 'onnx', 'triton',
    # Generic Data Terms
    'machine learning', 'deep learning', 'nlp', 'natural language processing',
    'computer vision', 'neural networks', 'neural network', 'ai', 'artificial intelligence',
    'data science', 'data analysis', 'data analytics', 'data mining', 'data modeling',
    'predictive modeling', 'statistical analysis', 'statistics', 'regression',
    'classification', 'clustering', 'reinforcement learning', 'supervised learning',
    'unsupervised learning', 'feature engineering', 'model training', 'model deployment',
    'a/b testing', 'experimentation', 'recommendation systems', 'recommender systems',

    # ============== DATABASES ==============
    # Relational
    'mysql', 'postgresql', 'postgres', 'oracle', 'sqlserver', 'sql server', 'mssql',
    'sqlite', 'mariadb', 'db2', 'cockroachdb', 'tidb', 'vitess', 'yugabyte',
    'supabase', 'planetscale', 'neon',
    # NoSQL Document
    'mongodb', 'couchdb', 'couchbase', 'documentdb', 'cosmosdb', 'firestore',
    'fauna', 'faunadb', 'ravendb',
    # Key-Value
    'redis', 'memcached', 'etcd', 'consul', 'hazelcast', 'aerospike',
    # Column-Family
    'cassandra', 'hbase', 'scylla', 'bigtable',
    # Graph
    'neo4j', 'neptune', 'arangodb', 'dgraph', 'tigergraph', 'janusgraph',
    # Time Series
    'influxdb', 'timescaledb', 'questdb', 'clickhouse', 'druid',
    # Search
    'elasticsearch', 'opensearch', 'solr', 'algolia', 'meilisearch', 'typesense',
    # Vector
    'pinecone', 'weaviate', 'milvus', 'qdrant', 'chroma', 'pgvector',
    # ORM & Query
    'graphql', 'prisma', 'sequelize', 'typeorm', 'sqlalchemy', 'peewee', 'tortoise',
    'knex', 'objection', 'bookshelf', 'mongoose', 'mongoengine',
    # Generic Terms
    'database', 'databases', 'database management', 'data management', 'sql database',
    'nosql', 'relational database', 'rdbms', 'data storage', 'database design',
    'database administration', 'dba', 'data modeling', 'schema design', 'indexing',
    'query optimization', 'stored procedures', 'triggers', 'views', 'transactions',

    # ============== CLOUD & INFRASTRUCTURE ==============
    # Cloud Providers
    'aws', 'amazon web services', 'azure', 'microsoft azure', 'gcp', 'google cloud',
    'google cloud platform', 'digitalocean', 'linode', 'vultr', 'hetzner',
    'oracle cloud', 'ibm cloud', 'alibaba cloud', 'cloudflare',
    # AWS Services
    'ec2', 's3', 'lambda', 'rds', 'dynamodb', 'sqs', 'sns', 'kinesis', 'redshift',
    'athena', 'glue', 'emr', 'ecs', 'eks', 'fargate', 'cloudfront', 'route53',
    'api gateway', 'cloudwatch', 'cloudformation', 'cdk', 'sam', 'amplify',
    'cognito', 'iam', 'secrets manager', 'parameter store', 'step functions',
    # Azure Services
    'azure functions', 'azure devops', 'azure ad', 'azure storage', 'azure sql',
    'cosmos db', 'azure kubernetes', 'aks', 'azure container', 'app service',
    # GCP Services
    'compute engine', 'cloud functions', 'cloud run', 'gke', 'bigquery',
    'cloud storage', 'pubsub', 'dataflow', 'cloud sql',
    # Containers & Orchestration
    'docker', 'kubernetes', 'k8s', 'openshift', 'rancher', 'nomad', 'swarm',
    'podman', 'containerd', 'cri-o', 'helm', 'kustomize', 'argocd', 'flux',
    'istio', 'linkerd', 'envoy', 'consul', 'vault',
    # IaC
    'terraform', 'pulumi', 'ansible', 'puppet', 'chef', 'saltstack',
    'cloudformation', 'cdk', 'crossplane', 'bicep', 'arm templates',
    # CI/CD
    'jenkins', 'github actions', 'gitlab ci', 'circleci', 'travis ci', 'teamcity',
    'bamboo', 'azure pipelines', 'bitbucket pipelines', 'drone', 'concourse',
    'tekton', 'spinnaker', 'harness', 'codefresh', 'buildkite',
    'ci/cd', 'cicd', 'continuous integration', 'continuous deployment', 'continuous delivery',
    # Monitoring & Observability
    'prometheus', 'grafana', 'datadog', 'newrelic', 'new relic', 'splunk', 'elk',
    'elastic stack', 'kibana', 'logstash', 'fluentd', 'fluent bit', 'loki',
    'jaeger', 'zipkin', 'opentelemetry', 'otel', 'sentry', 'pagerduty', 'opsgenie',
    'nagios', 'zabbix', 'icinga', 'dynatrace', 'appdynamics', 'instana',
    # Generic Terms
    'cloud', 'cloud computing', 'cloud platform', 'cloud services', 'cloud infrastructure',
    'cloud native', 'cloud architecture', 'hybrid cloud', 'multi-cloud',
    'infrastructure', 'infrastructure as code', 'iac', 'devops', 'dev ops',
    'site reliability', 'sre', 'platform engineering', 'deployment', 'provisioning',
    'container', 'containerization', 'orchestration', 'scaling', 'auto scaling',
    'load balancing', 'high availability', 'disaster recovery', 'fault tolerance',

    # ============== VERSION CONTROL ==============
    'git', 'github', 'gitlab', 'bitbucket', 'svn', 'subversion', 'mercurial',
    'perforce', 'azure repos', 'aws codecommit',
    'version control', 'source control', 'git version control', 'vcs',
    'branching', 'merging', 'pull requests', 'code review', 'gitflow', 'trunk based',

    # ============== APIs & PROTOCOLS ==============
    'rest', 'restful', 'rest api', 'restful api', 'api', 'apis', 'web api',
    'graphql', 'grpc', 'protobuf', 'websocket', 'websockets', 'socket.io',
    'soap', 'xml-rpc', 'json-rpc', 'rpc',
    'oauth', 'oauth2', 'openid', 'openid connect', 'oidc', 'jwt', 'json web token',
    'saml', 'ldap', 'sso', 'single sign-on',
    'openapi', 'swagger', 'api documentation', 'postman', 'insomnia',
    'api gateway', 'api management', 'rate limiting', 'throttling',
    'http', 'https', 'http/2', 'http/3', 'quic', 'tcp', 'udp', 'mqtt', 'amqp',
    'api development', 'api design', 'api integration', 'web services', 'microservices api',

    # ============== TESTING ==============
    # Unit Testing
    'jest', 'mocha', 'chai', 'jasmine', 'ava', 'vitest', 'tap',
    'pytest', 'unittest', 'nose', 'doctest',
    'junit', 'testng', 'mockito', 'powermock',
    'rspec', 'minitest',
    'phpunit', 'pest',
    'xunit', 'nunit', 'mstest',
    'go test', 'ginkgo',
    # E2E & Integration
    'selenium', 'cypress', 'playwright', 'puppeteer', 'webdriver',
    'testcafe', 'nightwatch', 'protractor', 'appium', 'detox',
    'cucumber', 'behave', 'specflow', 'karate',
    # API Testing
    'postman', 'insomnia', 'rest assured', 'supertest', 'httpx', 'requests',
    # Performance Testing
    'jmeter', 'gatling', 'locust', 'k6', 'artillery', 'vegeta', 'wrk',
    # Other
    'sonarqube', 'sonar', 'codeclimate', 'coveralls', 'codecov',
    # Generic Terms
    'testing', 'unit testing', 'integration testing', 'e2e testing', 'end-to-end testing',
    'functional testing', 'regression testing', 'smoke testing', 'load testing',
    'performance testing', 'stress testing', 'security testing', 'penetration testing',
    'test automation', 'automated testing', 'manual testing', 'qa', 'quality assurance',
    'tdd', 'test driven development', 'bdd', 'behavior driven development',
    'test cases', 'test plans', 'test coverage', 'code coverage', 'mocking', 'stubbing',

    # ============== OPERATING SYSTEMS & SERVERS ==============
    'linux', 'ubuntu', 'debian', 'centos', 'rhel', 'red hat', 'fedora', 'arch',
    'alpine', 'amazon linux', 'suse', 'opensuse',
    'unix', 'freebsd', 'openbsd',
    'windows', 'windows server', 'active directory',
    'macos', 'mac os',
    'nginx', 'apache', 'httpd', 'iis', 'caddy', 'traefik', 'haproxy',
    'tomcat', 'jetty', 'wildfly', 'jboss', 'weblogic', 'websphere',

    # ============== SECURITY ==============
    'security', 'cybersecurity', 'infosec', 'information security', 'appsec',
    'application security', 'network security', 'cloud security', 'devsecops',
    'penetration testing', 'pentest', 'ethical hacking', 'vulnerability assessment',
    'owasp', 'owasp top 10', 'cve', 'cvss',
    'encryption', 'cryptography', 'hashing', 'ssl', 'tls', 'https', 'certificates',
    'firewall', 'waf', 'web application firewall', 'ids', 'ips', 'intrusion detection',
    'vpn', 'zero trust', 'identity management', 'access control', 'rbac', 'abac',
    'siem', 'soc', 'security operations', 'incident response', 'threat modeling',
    'compliance', 'gdpr', 'hipaa', 'pci', 'pci-dss', 'sox', 'iso 27001', 'soc2',
    'nist', 'cis', 'security audit', 'risk assessment', 'security architecture',
    'malware analysis', 'forensics', 'reverse engineering',
    'burp suite', 'metasploit', 'nmap', 'wireshark', 'kali',

    # ============== NETWORKING ==============
    'networking', 'network administration', 'network engineering',
    'tcp/ip', 'dns', 'dhcp', 'http', 'https', 'ftp', 'ssh', 'smtp',
    'routing', 'switching', 'vlan', 'subnet', 'cidr', 'nat', 'vpn',
    'load balancer', 'reverse proxy', 'cdn', 'content delivery network',
    'cisco', 'juniper', 'arista', 'fortinet', 'palo alto',
    'ccna', 'ccnp', 'ccie', 'network+',

    # ============== PROJECT MANAGEMENT & METHODOLOGIES ==============
    'agile', 'scrum', 'kanban', 'lean', 'waterfall', 'prince2', 'safe',
    'agile methodology', 'scrum methodology', 'agile development',
    'sprint', 'sprint planning', 'retrospective', 'daily standup', 'backlog',
    'user stories', 'acceptance criteria', 'definition of done',
    'project management', 'program management', 'portfolio management',
    'stakeholder management', 'risk management', 'change management',
    'sdlc', 'software development lifecycle',

    # ============== DESIGN & UX ==============
    'figma', 'sketch', 'adobe xd', 'invision', 'zeplin', 'framer',
    'photoshop', 'illustrator', 'after effects', 'premiere', 'lightroom',
    'canva', 'miro', 'whimsical', 'lucidchart', 'draw.io', 'balsamiq',
    'ui', 'ux', 'ui/ux', 'ux/ui', 'user interface', 'user experience',
    'ui design', 'ux design', 'product design', 'visual design', 'graphic design',
    'interaction design', 'information architecture', 'wireframing', 'prototyping',
    'user research', 'usability testing', 'a/b testing', 'heuristic evaluation',
    'design systems', 'component library', 'style guide', 'design tokens',
    'accessibility', 'wcag', 'a11y', 'inclusive design',
    'responsive design', 'mobile first', 'adaptive design',

    # ============== TOOLS & PRODUCTIVITY ==============
    'jira', 'confluence', 'trello', 'asana', 'monday', 'clickup', 'linear',
    'notion', 'coda', 'airtable', 'basecamp', 'wrike', 'smartsheet',
    'slack', 'teams', 'microsoft teams', 'discord', 'zoom', 'google meet',
    'vs code', 'vscode', 'visual studio', 'intellij', 'pycharm', 'webstorm',
    'eclipse', 'netbeans', 'xcode', 'android studio', 'sublime', 'atom', 'vim', 'neovim', 'emacs',
    'datagrip', 'dbeaver', 'pgadmin', 'mongodb compass',

    # ============== SOFT SKILLS ==============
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
    'negotiation', 'conflict resolution', 'stakeholder management',
    'customer focus', 'customer service', 'client management',
    'emotional intelligence', 'empathy', 'active listening',
    'self-motivated', 'independent', 'autonomous', 'ownership',

    # ============== CERTIFICATIONS ==============
    # Cloud
    'aws certified', 'aws solutions architect', 'aws developer', 'aws sysops',
    'azure certified', 'az-900', 'az-104', 'az-204', 'az-305', 'az-400',
    'gcp certified', 'google cloud certified', 'professional cloud architect',
    # Security
    'cissp', 'cism', 'cisa', 'ceh', 'oscp', 'comptia security+', 'security+',
    'comptia', 'comptia a+', 'comptia network+', 'comptia linux+',
    # Project Management
    'pmp', 'capm', 'prince2', 'psm', 'csm', 'scrum master', 'product owner',
    'safe agilist', 'itil', 'six sigma', 'lean six sigma',
    # Data
    'cda', 'cdp', 'google data analytics', 'aws data analytics',
    # Development
    'oracle certified', 'java certified', 'microsoft certified', 'mcsa', 'mcse',

    # ============== DOMAINS & INDUSTRIES ==============
    'fintech', 'finance', 'banking', 'trading', 'payments', 'insurance',
    'healthtech', 'healthcare', 'medical', 'pharma', 'biotech', 'life sciences',
    'edtech', 'education', 'e-learning', 'lms',
    'ecommerce', 'e-commerce', 'retail', 'marketplace', 'supply chain', 'logistics',
    'adtech', 'advertising', 'marketing', 'martech', 'seo', 'sem',
    'gaming', 'game development', 'unity', 'unreal', 'game design',
    'iot', 'internet of things', 'embedded', 'embedded systems', 'firmware',
    'robotics', 'automation', 'rpa', 'uipath', 'automation anywhere',
    'ar', 'vr', 'augmented reality', 'virtual reality', 'xr', 'metaverse',
    'blockchain', 'web3', 'crypto', 'cryptocurrency', 'smart contracts', 'solidity',
    'ethereum', 'bitcoin', 'nft', 'defi', 'dao',
    'saas', 'paas', 'iaas', 'b2b', 'b2c', 'd2c', 'enterprise', 'startup',

    # ============== ROLES & TITLES ==============
    'full stack', 'fullstack', 'full-stack', 'frontend developer', 'backend developer',
    'software engineer', 'software developer', 'web developer', 'mobile developer',
    'devops engineer', 'sre', 'site reliability engineer', 'platform engineer',
    'data engineer', 'data scientist', 'data analyst', 'ml engineer', 'ai engineer',
    'cloud engineer', 'cloud architect', 'solutions architect', 'technical architect',
    'security engineer', 'security analyst', 'penetration tester',
    'qa engineer', 'test engineer', 'sdet', 'automation engineer',
    'product manager', 'project manager', 'engineering manager', 'tech lead',
    'technical lead', 'team lead', 'cto', 'vp engineering',

    # ============== GENERIC TERMS ==============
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
    'twelve factor', '12 factor', 'solid principles', 'dry', 'kiss', 'yagni',
}

# Skill aliases - map variations to canonical form (100+ mappings)
SKILL_ALIASES = {
    # Frontend variations
    'frontend development': 'frontend',
    'front-end development': 'frontend',
    'front end development': 'frontend',
    'front end': 'frontend',
    'front-end': 'frontend',
    'ui development': 'frontend',
    'client side': 'frontend',
    'client-side': 'frontend',
    'client side development': 'frontend',

    # Backend variations
    'backend development': 'backend',
    'back-end development': 'backend',
    'back end development': 'backend',
    'back end': 'backend',
    'back-end': 'backend',
    'backend programming': 'backend',
    'server-side': 'backend',
    'server side': 'backend',
    'server development': 'backend',
    'server-side development': 'backend',

    # Database variations
    'database management': 'database',
    'data management': 'database',
    'database administration': 'database',
    'database design': 'database',
    'db management': 'database',
    'data storage': 'database',
    'relational databases': 'database',
    'nosql databases': 'nosql',

    # Cloud variations
    'cloud computing': 'cloud',
    'cloud platform': 'cloud',
    'cloud platforms': 'cloud',
    'cloud services': 'cloud',
    'cloud infrastructure': 'cloud',
    'cloud architecture': 'cloud',
    'cloud technologies': 'cloud',
    'cloud native': 'cloud',
    'amazon web services': 'aws',
    'microsoft azure': 'azure',
    'google cloud platform': 'gcp',

    # Version control variations
    'version control': 'git',
    'source control': 'git',
    'version control systems': 'git',
    'source code management': 'git',
    'scm': 'git',

    # API variations
    'api development': 'api',
    'rest api': 'api',
    'restful api': 'api',
    'restful apis': 'api',
    'rest apis': 'api',
    'web services': 'api',
    'web apis': 'api',
    'api design': 'api',
    'api integration': 'api',

    # Testing variations
    'software testing': 'testing',
    'test driven development': 'tdd',
    'test-driven development': 'tdd',
    'quality assurance': 'qa',
    'automated testing': 'testing',
    'test automation': 'testing',
    'unit tests': 'unit testing',
    'integration tests': 'integration testing',
    'end to end testing': 'e2e testing',
    'end-to-end testing': 'e2e testing',

    # Agile variations
    'agile methodology': 'agile',
    'agile methodologies': 'agile',
    'agile development': 'agile',
    'agile practices': 'agile',
    'scrum methodology': 'scrum',
    'scrum framework': 'scrum',

    # Soft skills variations
    'team collaboration': 'teamwork',
    'team player': 'teamwork',
    'collaborative': 'teamwork',
    'cross-functional collaboration': 'teamwork',
    'problem-solving': 'problem solving',
    'problem-solving skills': 'problem solving',
    'analytical skills': 'analytical',
    'analytical thinking': 'analytical',
    'critical thinking skills': 'critical thinking',
    'communication skills': 'communication',
    'written communication': 'communication',
    'verbal communication': 'communication',
    'leadership skills': 'leadership',
    'team leadership': 'leadership',
    'project management skills': 'project management',
    'time management skills': 'time management',

    # Mobile variations
    'mobile development': 'mobile',
    'mobile app': 'mobile',
    'mobile apps': 'mobile',
    'mobile application': 'mobile',
    'mobile applications': 'mobile',
    'app development': 'mobile',
    'ios development': 'ios',
    'android development': 'android',

    # DevOps variations
    'devops practices': 'devops',
    'devops engineering': 'devops',
    'ci cd': 'ci/cd',
    'ci/cd pipelines': 'ci/cd',
    'continuous integration': 'ci/cd',
    'continuous deployment': 'ci/cd',
    'continuous delivery': 'ci/cd',
    'container orchestration': 'kubernetes',
    'containerization': 'docker',
    'infrastructure as code': 'terraform',

    # Programming variations
    'javascript proficiency': 'javascript',
    'python proficiency': 'python',
    'java proficiency': 'java',
    'programming skills': 'programming',
    'coding skills': 'programming',
    'software development skills': 'software development',

    # ML/AI variations
    'machine learning models': 'machine learning',
    'ml models': 'machine learning',
    'deep learning models': 'deep learning',
    'artificial intelligence': 'ai',
    'data science skills': 'data science',
    'data analysis skills': 'data analysis',
    'data analytics skills': 'data analytics',
    'nlp techniques': 'nlp',
    'natural language processing': 'nlp',
    'computer vision techniques': 'computer vision',

    # Security variations
    'information security': 'security',
    'cybersecurity skills': 'cybersecurity',
    'application security': 'security',
    'network security': 'security',
    'security best practices': 'security',

    # Architecture variations
    'system design': 'architecture',
    'software architecture': 'architecture',
    'system architecture': 'architecture',
    'microservices architecture': 'microservices',
    'distributed systems': 'architecture',

    # Framework specific
    'react.js': 'react',
    'reactjs': 'react',
    'vue.js': 'vue',
    'vuejs': 'vue',
    'node.js': 'nodejs',
    'express.js': 'express',
    'next.js': 'nextjs',
    'nuxt.js': 'nuxt',
    'spring boot': 'springboot',
    '.net core': 'dotnet',
    'asp.net': 'dotnet',
}

# Semantic skill groups (for understanding similar skills)
SKILL_GROUPS = {
    'frontend': ['react', 'angular', 'vue', 'svelte', 'javascript', 'typescript', 'html', 'css',
                 'frontend', 'ui', 'nextjs', 'nuxt', 'redux', 'webpack', 'vite', 'tailwind', 'bootstrap'],
    'backend': ['python', 'java', 'node', 'nodejs', 'django', 'flask', 'fastapi', 'spring', 'springboot',
                'express', 'backend', 'api', 'server', 'rest', 'graphql', 'microservices'],
    'database': ['sql', 'mysql', 'postgresql', 'postgres', 'mongodb', 'redis', 'database', 'nosql',
                 'elasticsearch', 'cassandra', 'dynamodb', 'firebase', 'data storage', 'oracle'],
    'cloud': ['aws', 'azure', 'gcp', 'cloud', 'serverless', 'lambda', 'ec2', 's3', 'cloud computing',
              'cloud platform', 'cloud infrastructure', 'digitalocean', 'heroku'],
    'devops': ['docker', 'kubernetes', 'k8s', 'ci/cd', 'jenkins', 'devops', 'terraform', 'ansible',
               'deployment', 'github actions', 'gitlab ci', 'circleci', 'infrastructure'],
    'ml': ['machine learning', 'deep learning', 'tensorflow', 'pytorch', 'keras', 'nlp', 'ai',
           'data science', 'neural networks', 'computer vision', 'sklearn', 'pandas', 'numpy'],
    'mobile': ['android', 'ios', 'react native', 'flutter', 'mobile', 'swift', 'kotlin',
               'mobile development', 'app development', 'xamarin', 'ionic'],
    'testing': ['testing', 'jest', 'pytest', 'selenium', 'cypress', 'qa', 'tdd', 'unit testing',
                'integration testing', 'e2e', 'test automation', 'quality assurance', 'playwright'],
    'security': ['security', 'cybersecurity', 'infosec', 'penetration testing', 'owasp', 'encryption',
                 'ssl', 'tls', 'firewall', 'vpn', 'compliance', 'vulnerability'],
    'data': ['data engineering', 'data pipeline', 'etl', 'spark', 'hadoop', 'kafka', 'airflow',
             'data warehouse', 'bigquery', 'redshift', 'snowflake', 'dbt'],
}


def load_models():
    """Load ML models on startup."""
    global models, sentence_model
    model_dir = "models"

    try:
        models['tfidf'] = joblib.load(os.path.join(model_dir, 'tfidf.joblib'))
        models['classifier'] = joblib.load(os.path.join(model_dir, 'classifier.joblib'))
        models['label_encoder'] = joblib.load(os.path.join(model_dir, 'label_encoder.joblib'))
        models['categories'] = joblib.load(os.path.join(model_dir, 'categories.joblib'))
        print("ML models loaded!")
    except Exception as e:
        print(f"Error loading ML models: {e}")

    # Load Sentence-BERT model
    try:
        print("Loading Sentence-BERT model...")
        sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("Sentence-BERT loaded!")
    except Exception as e:
        print(f"Error loading Sentence-BERT: {e}")


@app.on_event("startup")
async def startup_event():
    load_models()


# Response models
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


def extract_skills(text: str) -> set:
    """Extract skills from text using skills database and aliases."""
    text_lower = text.lower()
    found_skills = set()

    # First, check for alias phrases and normalize them
    for alias, canonical in SKILL_ALIASES.items():
        pattern = r'\b' + re.escape(alias) + r'\b'
        if re.search(pattern, text_lower):
            found_skills.add(canonical)

    # Then check for direct skill matches
    for skill in SKILLS_DATABASE:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            # Normalize using aliases if available
            canonical = SKILL_ALIASES.get(skill, skill)
            found_skills.add(canonical)

    return found_skills


def get_semantic_similarity(text1: str, text2: str) -> float:
    """Calculate semantic similarity using Sentence-BERT."""
    global sentence_model
    if sentence_model is None:
        return 0.0

    try:
        embeddings = sentence_model.encode([text1, text2], convert_to_tensor=True)
        similarity = util.cos_sim(embeddings[0], embeddings[1]).item()
        return float(similarity)
    except Exception as e:
        print(f"Error in semantic similarity: {e}")
        return 0.0


def find_semantic_skill_matches(resume_skills: set, job_skills: set, threshold: float = 0.5) -> List[dict]:
    """Find semantically similar skills that aren't exact matches."""
    global sentence_model
    if sentence_model is None:
        return []

    semantic_matches = []
    unmatched_resume = resume_skills - job_skills
    unmatched_job = job_skills - resume_skills

    if not unmatched_resume or not unmatched_job:
        return []

    try:
        resume_list = list(unmatched_resume)
        job_list = list(unmatched_job)

        resume_embeddings = sentence_model.encode(resume_list, convert_to_tensor=True)
        job_embeddings = sentence_model.encode(job_list, convert_to_tensor=True)

        similarities = util.cos_sim(resume_embeddings, job_embeddings)

        for i, resume_skill in enumerate(resume_list):
            for j, job_skill in enumerate(job_list):
                sim = similarities[i][j].item()
                if sim >= threshold:
                    semantic_matches.append({
                        'resume_skill': resume_skill,
                        'job_skill': job_skill,
                        'similarity': round(sim, 2)
                    })

        # Sort by similarity
        semantic_matches.sort(key=lambda x: x['similarity'], reverse=True)
        return semantic_matches[:10]  # Top 10 matches

    except Exception as e:
        print(f"Error finding semantic matches: {e}")
        return []


def generate_recommendations(missing_skills: List[str], match_score: float, semantic_matches: List[dict]) -> List[str]:
    """Generate smart recommendations."""
    recommendations = []

    if match_score >= 80:
        recommendations.append("Excellent match! Your resume aligns very well with this job.")
    elif match_score >= 60:
        recommendations.append("Good match! Consider highlighting your relevant experience more prominently.")
    elif match_score >= 40:
        recommendations.append("Moderate match. Focus on developing the missing skills to strengthen your application.")
    else:
        recommendations.append("This role requires significant skill development. Consider entry-level positions first.")

    # Semantic matches insight
    if semantic_matches:
        similar_skills = [f"{m['resume_skill']} (similar to {m['job_skill']})" for m in semantic_matches[:3]]
        recommendations.append(f"Your transferable skills: {', '.join(similar_skills)}")

    # Missing skills recommendations
    if missing_skills:
        # Group missing skills by category
        priority_skills = [s for s in missing_skills if s in ['python', 'java', 'javascript', 'react', 'aws', 'docker', 'kubernetes', 'sql']]
        if priority_skills:
            recommendations.append(f"High-priority skills to learn: {', '.join(priority_skills[:4])}")
        elif len(missing_skills) <= 3:
            recommendations.append(f"Skills to add: {', '.join(missing_skills)}")
        else:
            recommendations.append(f"Consider learning {len(missing_skills)} additional skills mentioned in the job description.")

    return recommendations


# Endpoints
@app.get("/")
async def root():
    return {
        "message": "Resume Predictor & Job Matcher API",
        "version": "2.1.0",
        "features": ["Category Prediction", "Semantic Job Matching with SBERT"]
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        models_loaded=bool(models),
        categories_count=len(models.get('categories', [])),
        sentence_model_loaded=sentence_model is not None
    )


@app.get("/categories", response_model=List[str])
async def get_categories():
    if 'categories' not in models:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return models['categories']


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


@app.post("/predict", response_model=PredictionResponse)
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
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error: {str(e)}")

    return PredictionResponse(**predict_with_probabilities(text))


@app.post("/predict-text", response_model=PredictionResponse)
async def predict_from_text(request: TextAnalysisRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    return PredictionResponse(**predict_with_probabilities(request.text))


@app.post("/match", response_model=MatchResponse)
async def match_resume_to_job(request: MatchRequest):
    if not request.resume.strip():
        raise HTTPException(status_code=400, detail="Resume cannot be empty")
    if not request.job_description.strip():
        raise HTTPException(status_code=400, detail="Job description cannot be empty")

    # Extract skills
    resume_skills = extract_skills(request.resume)
    job_skills = extract_skills(request.job_description)

    # Exact matches
    matched_skills = resume_skills.intersection(job_skills)
    missing_skills = job_skills - resume_skills

    # Semantic similarity of full text
    semantic_similarity = get_semantic_similarity(request.resume, request.job_description) * 100

    # Find semantic skill matches
    semantic_matches = find_semantic_skill_matches(resume_skills, job_skills, threshold=0.5)

    # Calculate scores
    if job_skills:
        exact_match_score = len(matched_skills) / len(job_skills) * 100
        semantic_bonus = len(semantic_matches) * 2  # Bonus for similar skills
    else:
        exact_match_score = 0
        semantic_bonus = 0

    # Combined score
    match_score = (exact_match_score * 0.4) + (semantic_similarity * 0.4) + min(semantic_bonus, 20) * 0.2

    # Generate recommendations
    recommendations = generate_recommendations(list(missing_skills), match_score, semantic_matches)

    return MatchResponse(
        match_score=round(match_score, 1),
        match_percentage=f"{match_score:.1f}%",
        matched_skills=sorted(list(matched_skills)),
        missing_skills=sorted(list(missing_skills)),
        semantic_matches=[SemanticMatch(**m) for m in semantic_matches],
        resume_skills=sorted(list(resume_skills)),
        job_skills=sorted(list(job_skills)),
        recommendations=recommendations,
        similarity_score=round(semantic_similarity, 1)
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
