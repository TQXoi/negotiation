"""Use the installed vLLM backend option through its Python config API.

vLLM 0.8.5's CLI choices reject backend suffixes, although DecodingConfig and
GuidanceBackend implement them. Keep the vendor package unmodified.
"""
import sys


def main():
    import uvloop
    from vllm.config import DecodingConfig
    from vllm.entrypoints.openai.api_server import run_server
    from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.entrypoints.utils import cli_env_setup
    from vllm.utils import FlexibleArgumentParser
    validate_only = '--validate-config-only' in sys.argv
    argv = [a for a in sys.argv[1:] if a != '--validate-config-only']
    cli_env_setup()
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(argv)
    validate_parsed_serve_args(args)
    args.guided_decoding_backend = 'guidance:disable-any-whitespace'
    config = DecodingConfig(guided_decoding_backend=args.guided_decoding_backend)
    if validate_only:
        print('Validated CLI + DecodingConfig:', config.guided_decoding_backend)
        return
    uvloop.run(run_server(args))


if __name__ == '__main__':
    main()
