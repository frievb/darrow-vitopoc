# Update the version is required to trigger a new build!
__version__ = "0.0.2"

# This is used in all build/* branches, during a build like that we:
# Remove the version above: sed -i '/__version__/d' sam_infra_helper/_version.py
# Rename this to 'version': sed -i 's/__dev_version__/__version__/g' sam_infra_helper/_version.py
# DEAR programmer: there is a regex scanning this file for semantic version strings.
# Do not write any other versions here, not even in the comments!
__dev_version__ = "0.0.2.dev0"
