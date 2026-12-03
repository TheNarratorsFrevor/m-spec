{
  description = "m-spec: context-aware drift detection between a Figma export and a Playwright screenshot";
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      each = f: nixpkgs.lib.genAttrs systems (s: f nixpkgs.legacyPackages.${s});
      py = pkgs: pkgs.python3.withPackages (p: [ p.numpy p.scipy p.pillow ]);
    in {
      packages = each (pkgs: {
        default = pkgs.writeShellScriptBin "m-spec" ''exec ${py pkgs}/bin/python ${./mspec.py} "$@"'';
      });
      devShells = each (pkgs: {
        default = pkgs.mkShell { packages = [ (py pkgs) ]; };
        # webtest.py: renders HTML fixtures with real browsers
        web = pkgs.mkShell {
          packages = [ (pkgs.python3.withPackages (p: [ p.numpy p.scipy p.pillow p.playwright ])) ];
          PLAYWRIGHT_BROWSERS_PATH = pkgs.playwright-driver.browsers;
          PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS = "true";
        };
      });
    };
}
