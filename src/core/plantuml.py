"""
PlantUML tools for validation, rendering, and parsing diagrams.
"""

import re
import zlib
import base64
import requests


from typing import Dict, List, Any
from src.core.models import PlantUMLResult
from src.core.logger import Logger


class PlantUMLTool:
    """
    Tool for validating and rendering PlantUML diagrams.
    
    This class interfaces with a PlantUML server to check syntax
    and generate diagram URLs.
    """
    
    def __init__(self, host: str):
        """
        Initialize PlantUML tool.
        
        Args:
            host: PlantUML server host URL
        """
        self.host = host
        Logger.log_info(f"PlantUML tool initialized with host: {host}")

    def extract_plantuml(self, text: str) -> str:
        """
        Extract PlantUML code from markdown blocks or raw text.
        
        Args:
            text: Text containing PlantUML code
            
        Returns:
            Extracted PlantUML code or empty string
        """
        if not text:
            return ""
        
        # Try to extract from ```plantuml ... ```
        fence_match = re.search(
            r"```\s*plantuml\s*(.*?)```",
            text,
            re.DOTALL | re.IGNORECASE
        )
        if fence_match:
            return fence_match.group(1).strip()
        
        # Try to extract from @startuml ... @enduml
        tag_match = re.search(
            r"@startuml.*?@enduml",
            text,
            re.DOTALL | re.IGNORECASE
        )
        if tag_match:
            return tag_match.group(0).strip()
        
        return text.strip()

    def _encode_plantuml(self, plantuml_code: str) -> str:
        """
        Encode PlantUML code for URL.
        
        Args:
            plantuml_code: Raw PlantUML code
            
        Returns:
            URL-safe encoded string
        """
        code = plantuml_code.strip()
        
        if not code.startswith("@startuml"):
            code = f"@startuml\n{code}"
        if not code.endswith("@enduml"):
            code = f"{code}\n@enduml"
        
        compressed = zlib.compress(code.encode('utf-8'))[2:-4]
        encoded = base64.b64encode(compressed).translate(
            bytes.maketrans(
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
                b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"
            )
        ).decode('utf-8')
        
        return encoded

    def get_diagram_url(self, plantuml_code: str, format: str = "png") -> str:
        """
        Generate a viewable URL for the PlantUML diagram.
        
        Args:
            plantuml_code: PlantUML diagram code
            format: Output format (png, svg, etc.)
            
        Returns:
            URL to view the diagram
        """
        diagram_code = self.extract_plantuml(plantuml_code)
        encoded = self._encode_plantuml(diagram_code)
        return f"{self.host}/{format}/{encoded}"
        
    def check_syntax(self, plantuml_code: str, timeout: int = 5) -> PlantUMLResult:
        """
        Validate PlantUML syntax with detailed error extraction.
        
        Args:
            plantuml_code: PlantUML code to validate
            timeout: Request timeout in seconds
            
        Returns:
            PlantUMLResult with validation status and detailed error if applicable.
        """
        Logger.log_info("Validating PlantUML syntax")
        
        try:
            diagram_code = self.extract_plantuml(plantuml_code)
            encoded = self._encode_plantuml(diagram_code)
            
            url_png = f"{self.host}/png/{encoded}"
            response = requests.get(url_png, timeout=timeout)
            
            if response.status_code == 200 and response.content[:4] == b'\x89PNG':
                Logger.log_info("Syntax validation passed (PNG rendered)")
                Logger.log_debug(f"Returning PlantUMLResult with is_valid=True, url={url_png}, svg_url={self.host}/svg/{encoded}")
                return PlantUMLResult(
                    is_valid=True,
                    url=url_png,
                    svg_url=f"{self.host}/svg/{encoded}"
                )
            
            Logger.log_warning("PNG rendering failed. Fetching detailed syntax error...")
            url_txt = f"{self.host}/txt/{encoded}"
            error_response = requests.get(url_txt, timeout=timeout)
            
            detailed_error = error_response.text.strip()
            
            error_msg = f"PlantUML Syntax Error:\n{detailed_error}"
            Logger.log_error(f"Syntax error detected: {error_msg}")
            Logger.log_debug(f"Returning PlantUMLResult with is_valid=False, error={error_msg}")
            
            return PlantUMLResult(
                is_valid=False,
                error=error_msg
            )
            
        except requests.exceptions.RequestException as e:
            error_msg = f"PlantUML Server Connection Error: {str(e)}"
            Logger.log_error(error_msg)
            Logger.log_debug(f"Returning PlantUMLResult with is_valid=False, error={error_msg}")
            return PlantUMLResult(
                is_valid=False,
                error=error_msg
            )
            
        except Exception as e:
            error_msg = f"Unexpected error during syntax check: {str(e)}"
            Logger.log_error(error_msg)
            Logger.log_debug(f"Returning PlantUMLResult with is_valid=False, error={error_msg}")
            return PlantUMLResult(
                is_valid=False,
                error=error_msg
            )


class PlantUMLParser:
    """
    Parser for extracting structured information from PlantUML diagrams.
    
    Extracts classes, attributes, and relationships from PlantUML code
    for evaluation purposes.
    """
    
    def __init__(self, plantuml_code: str):
        """
        Initialize parser with PlantUML code.
        
        Args:
            plantuml_code: PlantUML diagram code
        """
        self.plantuml_code = plantuml_code
        self.classes: Dict[str, Dict[str, List[str]]] = {}
        self.relationships: List[Dict[str, Any]] = []
        self.parse()
    
    def parse(self) -> None:
        """Parse the PlantUML code."""
        try:
            self._extract_classes()
            self._extract_relationships()
            Logger.log_debug(
                f"Parsed {len(self.classes)} classes and "
                f"{len(self.relationships)} relationships"
            )
        except Exception as e:
            Logger.log_error(f"Parsing failed: {e}")
    
    def _extract_classes(self) -> None:
        """Extract class definitions and their attributes."""
        class_pattern = r'^\s*(?:class\s+)?(?:"([^"]+)"|(\w+))\s*\{([^}]*)\}'
        matches = re.finditer(
            class_pattern,
            self.plantuml_code,
            re.MULTILINE | re.DOTALL
        )
        
        for match in matches:
            class_name = match.group(1) or match.group(2)
            class_body = match.group(3)
            
            attributes = []
            for line in class_body.strip().split('\n'):
                line = line.strip()
                if line and not line.startswith('--'):
                    attributes.append(line)
            
            self.classes[class_name] = {'attributes': attributes}
    
    def _extract_relationships(self) -> None:
        """Extract relationships between classes with cardinalities."""
        rel_pattern = re.compile(
            r'^\s*(?:"([^"]+)"|(\w+))\s*'
            r'(?:"([^"]*)")?\s*'
            r'(<\|--|--\|>|<\|\.\.|\.\.\|>|<\.\.|\.\.>|\*--|--\*|o--|--o|-->|<--|--)\s*'
            r'(?:"([^"]*)")?\s*'
            r'(?:"([^"]+)"|(\w+))\s*$',
            re.MULTILINE
        )

        connector_to_type = {
            '<|--': 'generalization',
            '--|>': 'generalization',
            '<|..': 'implementation',
            '..|>': 'implementation',
            '<..': 'dependency',
            '..>': 'dependency',
            '*--': 'composition',
            '--*': 'composition',
            'o--': 'aggregation',
            '--o': 'aggregation',
            '-->': 'association',
            '<--': 'association',
            '--': 'association',
        }

        for match in rel_pattern.finditer(self.plantuml_code):
            source = match.group(1) or match.group(2)
            connector = match.group(4)
            target = match.group(6) or match.group(7)

            if not source or not target:
                continue

            self.relationships.append({
                'type': connector_to_type.get(connector, 'association'),
                'source': source,
                'target': target,
                'cardinality_source': match.group(3),
                'cardinality_target': match.group(5)
            })
