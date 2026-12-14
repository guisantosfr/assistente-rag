"""
Gera um conjunto de documentos corporativos fictícios em PDF para testes do
Assistente RAG.

Dependência:
    pip install pymupdf

Uso:
    python generate_sample_pdfs.py
    python generate_sample_pdfs.py --output-dir data/raw
    python generate_sample_pdfs.py --list

Os documentos, empresas, pessoas, sistemas e dados são inteiramente fictícios.
"""

from __future__ import annotations

import argparse
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pymupdf

DEFAULT_OUTPUT_DIR = Path("data/raw")
COMPANY_NAME = "Orbe Tecnologia e Serviços Ltda."
COMPANY_TAGLINE = "Documentação corporativa para ambiente de testes"
PAGE_WIDTH = 595.0
PAGE_HEIGHT = 842.0
MARGIN_LEFT = 50.0
MARGIN_RIGHT = 545.0
CONTENT_TOP_Y = 72.0
CONTENT_BOTTOM_Y = 780.0


@dataclass(frozen=True)
class Section:
    title: str
    paragraphs: tuple[str, ...] = ()
    bullets: tuple[str, ...] = ()
    subsections: tuple[Section, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.paragraphs, tuple):
            raise TypeError(
                f"Section.paragraphs deve ser uma tupla de strings (em '{self.title}')."
            )
        if not isinstance(self.bullets, tuple):
            raise TypeError(
                f"Section.bullets deve ser uma tupla de strings (em '{self.title}')."
            )
        if not isinstance(self.subsections, tuple):
            raise TypeError(
                f"Section.subsections deve ser uma tupla de Section (em '{self.title}')."
            )


@dataclass(frozen=True)
class Document:
    filename: str
    title: str
    document_type: str
    code: str
    version: str
    owner: str
    approver: str
    classification: str
    published: str
    review: str
    purpose: str
    scope: str
    sections: tuple[Section, ...]
    revision_notes: str = "Emissão inicial para ambiente de testes."


DOCUMENTS: tuple[Document, ...] = (
    Document(
        filename="politica_seguranca_informacao.pdf",
        title="Política de Segurança da Informação",
        document_type="Política interna",
        code="POL-SEG-001",
        version="1.2",
        owner="Gerência de Segurança da Informação",
        approver="Diretoria de Operações",
        classification="Uso interno",
        published="10/11/2026",
        review="10/11/2027",
        purpose=(
            "Estabelecer princípios, responsabilidades e requisitos mínimos para "
            "proteger informações, sistemas e recursos tecnológicos da Orbe."
        ),
        scope=(
            "Aplica-se a colaboradores, gestores, prestadores de serviço e terceiros "
            "que tenham acesso a informações ou recursos da organização."
        ),
        sections=(
            Section(
                "1. Princípios gerais",
                (
                    "As informações corporativas devem ser utilizadas exclusivamente para "
                    "finalidades legítimas relacionadas às atividades da organização. "
                    "Cada usuário é responsável pelas ações realizadas com suas credenciais.",
                    "A proteção da informação considera confidencialidade, integridade e "
                    "disponibilidade. Os controles devem ser proporcionais ao risco e à "
                    "classificação da informação.",
                ),
                (
                    "Acessar somente os dados necessários à execução das atividades.",
                    "Manter documentos e equipamentos protegidos contra acesso não autorizado.",
                    "Comunicar imediatamente situações suspeitas ou incidentes.",
                ),
            ),
            Section(
                "2. Classificação da informação",
                (
                    "Toda informação deve receber classificação compatível com seu conteúdo, "
                    "impacto potencial e requisitos contratuais ou legais.",
                ),
                (
                    "Pública: autorizada para divulgação externa.",
                    "Uso interno: destinada às atividades da organização, sem divulgação pública.",
                    "Confidencial: acesso restrito a pessoas ou áreas autorizadas.",
                    "Restrita: acesso excepcional, registrado e aprovado pelo responsável.",
                ),
            ),
            Section(
                "3. Controle de acesso",
                (
                    "O acesso deve seguir os princípios de menor privilégio e necessidade de "
                    "conhecimento. Gestores solicitam acessos para integrantes de suas equipes "
                    "por meio do portal de serviços.",
                    "Contas são individuais e não podem ser compartilhadas. A autenticação "
                    "multifator é obrigatória para acesso remoto e para sistemas classificados "
                    "como confidenciais ou restritos.",
                ),
                (
                    "A área responsável deve aprovar o perfil solicitado antes da concessão.",
                    "A revisão de acessos deve ocorrer trimestralmente.",
                    "A revogação deve ser solicitada no desligamento ou na mudança de função.",
                ),
            ),
            Section(
                "4. Uso aceitável dos recursos",
                (
                    "Equipamentos, redes, licenças e serviços corporativos devem ser utilizados "
                    "de forma responsável. É proibido instalar software sem autorização, "
                    "desativar mecanismos de proteção ou armazenar dados corporativos em "
                    "serviços pessoais não aprovados.",
                ),
            ),
            Section(
                "5. Armazenamento e compartilhamento",
                (
                    "Documentos de trabalho devem permanecer nos repositórios corporativos "
                    "aprovados. O compartilhamento externo exige justificativa, validação "
                    "do proprietário da informação e uso de mecanismo autorizado.",
                    "O envio de informações confidenciais para contas de e-mail pessoais é "
                    "proibido. Links públicos devem ser evitados e, quando excepcionalmente "
                    "autorizados, precisam ter prazo de expiração.",
                ),
            ),
            Section(
                "6. Incidentes de segurança",
                (
                    "Suspeitas de phishing, perda de equipamento, exposição indevida de dados, "
                    "malware ou uso irregular de credenciais devem ser comunicadas pelo canal "
                    "Central de Serviços, categoria Segurança da Informação.",
                    "O usuário não deve apagar evidências, investigar por conta própria ou "
                    "responder a mensagens suspeitas. A equipe de Segurança orientará as "
                    "medidas de contenção e preservação de evidências.",
                ),
            ),
            Section(
                "7. Exceções e descumprimento",
                (
                    "Exceções devem ser documentadas, justificadas pelo gestor e aprovadas "
                    "pela Gerência de Segurança da Informação. Toda exceção deve possuir "
                    "prazo de validade e controles compensatórios.",
                    "O descumprimento pode resultar na suspensão de acessos e em medidas "
                    "administrativas previstas nas normas internas e nos instrumentos aplicáveis.",
                ),
            ),
            Section(
                "8. Revisão e documentos relacionados",
                (
                    "Esta política deve ser revisada anualmente ou após mudanças relevantes "
                    "no ambiente tecnológico, nos riscos ou nas obrigações da organização.",
                    "Documentos relacionados: Procedimento de Gestão de Acessos (PRO-SEG-002), "
                    "Procedimento de Resposta a Incidentes (PRO-SEG-003) e Norma de Uso de "
                    "Recursos Tecnológicos (NOR-TI-001).",
                ),
            ),
        ),
    ),
    Document(
        filename="procedimento_gestao_acessos.pdf",
        title="Procedimento de Gestão de Acessos",
        document_type="Manual de procedimento",
        code="PRO-SEG-002",
        version="1.0",
        owner="Operações de TI",
        approver="Gerência de Segurança da Informação",
        classification="Uso interno",
        published="12/11/2026",
        review="12/11/2027",
        purpose="Descrever o fluxo para solicitar, aprovar, conceder, revisar e revogar acessos aos sistemas corporativos.",
        scope="Aplica-se a usuários internos, temporários e terceiros que necessitem de acesso aos sistemas da Orbe.",
        sections=(
            Section(
                "1. Papéis e responsabilidades",
                (),
                (
                    "Solicitante: informa usuário, sistema, perfil, justificativa e período de acesso.",
                    "Gestor imediato: valida a necessidade de negócio e o nível de permissão.",
                    "Proprietário do sistema: aprova acessos a informações sob sua responsabilidade.",
                    "Service Desk: executa a solicitação aprovada e registra evidências.",
                    "Segurança da Informação: define critérios, monitora exceções e realiza verificações.",
                ),
            ),
            Section(
                "2. Pré-requisitos",
                (
                    "O usuário deve possuir cadastro ativo no diretório corporativo. Solicitações "
                    "para terceiros devem informar empresa contratada, responsável interno e "
                    "data prevista para encerramento do vínculo.",
                    "Perfis privilegiados exigem justificativa específica e aprovação adicional "
                    "do proprietário do sistema.",
                ),
            ),
            Section(
                "3. Solicitação de acesso",
                (),
                (
                    "Acessar o Portal de Serviços e selecionar Identidade e Acessos.",
                    "Informar nome completo, identificador corporativo e área.",
                    "Selecionar o sistema e o perfil solicitado.",
                    "Descrever a atividade que justifica o acesso.",
                    "Informar data de início e, quando aplicável, data de término.",
                    "Enviar a solicitação para aprovação do gestor.",
                ),
            ),
            Section(
                "4. Aprovação e execução",
                (
                    "O gestor deve verificar se o perfil é compatível com a função do solicitante. "
                    "Quando o sistema possuir proprietário formal, a aprovação deste também é "
                    "obrigatória.",
                    "Após as aprovações, o Service Desk executa a concessão, registra data, "
                    "responsável e perfil aplicado e comunica o solicitante. Solicitações "
                    "incompletas devem ser devolvidas para correção.",
                ),
            ),
            Section(
                "5. Prazos de atendimento",
                (),
                (
                    "Acesso padrão: até 2 dias úteis após todas as aprovações.",
                    "Acesso privilegiado: até 3 dias úteis após aprovação de Segurança.",
                    "Revogação urgente: prioridade crítica, com início de tratamento imediato.",
                    "Os prazos são metas operacionais e podem variar em caso de indisponibilidade.",
                ),
            ),
            Section(
                "6. Alteração, revisão e revogação",
                (
                    "Mudanças de área ou função exigem reavaliação dos acessos existentes. O gestor "
                    "deve solicitar a remoção de permissões que deixaram de ser necessárias.",
                    "A revisão periódica ocorre a cada três meses. A ausência de confirmação do "
                    "gestor deve ser escalada à sua liderança; acessos sem justificativa válida "
                    "podem ser suspensos após avaliação.",
                    "No desligamento, o RH comunica o evento ao fluxo de identidade. A revogação "
                    "deve ocorrer conforme o horário efetivo do encerramento do vínculo e os "
                    "controles definidos para cada sistema.",
                ),
            ),
            Section(
                "7. Evidências e auditoria",
                (
                    "O chamado é o registro oficial da solicitação. Deve conter aprovações, "
                    "justificativa, sistema, perfil concedido, executor e horário da execução.",
                    "Registros devem ser preservados no sistema de chamados pelo prazo definido "
                    "na tabela corporativa de retenção.",
                ),
            ),
            Section(
                "8. Tratamento de falhas",
                (
                    "Se o acesso não funcionar após a concessão, o usuário deve responder ao "
                    "chamado original informando sistema, horário, mensagem apresentada e "
                    "atividade executada. Não se deve compartilhar senha ou código de MFA "
                    "durante o atendimento.",
                ),
            ),
        ),
    ),
    Document(
        filename="manual_onboarding_colaboradores.pdf",
        title="Manual de Integração de Colaboradores",
        document_type="Manual",
        code="MAN-RH-001",
        version="2.0",
        owner="People Operations",
        approver="Gerência de Pessoas",
        classification="Uso interno",
        published="05/11/2026",
        review="05/11/2027",
        purpose="Orientar novos colaboradores sobre as etapas de integração, recursos disponíveis e rotinas administrativas.",
        scope="Aplica-se a profissionais contratados em regime presencial, híbrido ou remoto.",
        sections=(
            Section(
                "1. Antes do primeiro dia",
                (
                    "Após a confirmação da contratação, People Operations envia as orientações "
                    "de admissão, a lista de documentos e a agenda inicial. O gestor deve indicar "
                    "um ponto focal para acompanhar a integração.",
                    "A solicitação de equipamentos e acessos deve ser aberta com antecedência. "
                    "A disponibilidade de itens específicos depende do modelo de trabalho e "
                    "da função.",
                ),
                (
                    "Concluir o envio dos documentos admissionais pelo canal indicado.",
                    "Confirmar endereço e horário de apresentação, quando presencial.",
                    "Informar necessidade de acessibilidade ou ajuste de equipamento.",
                ),
            ),
            Section(
                "2. Primeiro dia",
                (
                    "O primeiro dia contempla acolhimento institucional, apresentação da equipe, "
                    "orientações de segurança e conferência dos recursos de trabalho.",
                    "O colaborador deve testar o acesso ao e-mail, diretório, portal de serviços "
                    "e ferramentas utilizadas pela área. Problemas devem ser registrados na "
                    "Central de Serviços.",
                ),
            ),
            Section(
                "3. Primeira semana",
                (),
                (
                    "Participar da apresentação institucional e conhecer os canais internos.",
                    "Realizar os treinamentos obrigatórios disponibilizados na plataforma Aprender.",
                    "Revisar com o gestor as responsabilidades, prioridades e entregas iniciais.",
                    "Conhecer as políticas de segurança, privacidade e uso aceitável.",
                ),
            ),
            Section(
                "4. Equipamentos e suporte",
                (
                    "Equipamentos corporativos permanecem sob responsabilidade do colaborador "
                    "durante o vínculo. A instalação de programas deve seguir o catálogo aprovado.",
                    "Para solicitar suporte, acessar o Portal de Serviços e selecionar a categoria "
                    "correspondente. Em caso de perda ou roubo de equipamento, comunicar "
                    "imediatamente o Service Desk e a Segurança da Informação.",
                ),
            ),
            Section(
                "5. Jornada, ausências e férias",
                (
                    "A jornada e o registro de frequência seguem as regras aplicáveis ao contrato "
                    "e às orientações da área. Dúvidas sobre apontamentos devem ser encaminhadas "
                    "ao gestor e a People Operations.",
                    "Solicitações de férias devem ser registradas com antecedência mínima de "
                    "30 dias e dependem de aprovação da liderança e validação de RH.",
                ),
            ),
            Section(
                "6. Benefícios e reembolsos",
                (
                    "As informações atualizadas sobre benefícios estão disponíveis no Portal de "
                    "Pessoas. Alterações cadastrais devem ser comunicadas pelo canal oficial.",
                    "Despesas corporativas reembolsáveis devem ser submetidas no portal financeiro "
                    "em até 10 dias úteis após a despesa, acompanhadas de comprovante legível e "
                    "justificativa relacionada à atividade.",
                ),
            ),
            Section(
                "7. Acompanhamento de integração",
                (
                    "O gestor deve realizar conversas de acompanhamento ao final da primeira "
                    "semana e do primeiro mês. O objetivo é esclarecer dúvidas, revisar prioridades "
                    "e identificar necessidades de treinamento.",
                    "A conclusão da integração é registrada na plataforma Aprender. Treinamentos "
                    "pendentes devem possuir responsável e prazo acordado.",
                ),
            ),
            Section(
                "8. Canais úteis",
                (),
                (
                    "People Operations: dúvidas sobre admissão, benefícios, férias e dados cadastrais.",
                    "Central de Serviços: equipamentos, contas, sistemas e suporte técnico.",
                    "Segurança da Informação: suspeitas de fraude, phishing e incidentes.",
                    "Ouvidoria: relatos de conduta e situações que exijam tratamento independente.",
                ),
            ),
        ),
    ),
    Document(
        filename="documentacao_tecnica_portal_servicos.pdf",
        title="Documentação Técnica — Portal de Serviços",
        document_type="Documentação técnica",
        code="DOC-TEC-014",
        version="1.3",
        owner="Arquitetura e Engenharia de Software",
        approver="Coordenação de Tecnologia",
        classification="Confidencial",
        published="18/11/2026",
        review="18/05/2027",
        purpose="Descrever a arquitetura lógica, integrações, requisitos operacionais e procedimentos de suporte do Portal de Serviços.",
        scope="Documento destinado às equipes de desenvolvimento, infraestrutura, suporte e segurança autorizadas.",
        sections=(
            Section(
                "1. Visão geral",
                (
                    "O Portal de Serviços centraliza solicitações internas, aprovações e acompanhamento "
                    "de chamados. A aplicação utiliza arquitetura web em camadas, com interface "
                    "frontend, API de aplicação e banco de dados relacional.",
                    "O ambiente de produção é disponibilizado por meio do endereço interno "
                    "portal.orbe.intra. O endereço é fictício e não representa um serviço público.",
                ),
            ),
            Section(
                "2. Componentes da solução",
                (),
                (
                    "Frontend: aplicação web responsável pela interação com usuários e gestores.",
                    "API: valida regras de negócio, autentica requisições e integra serviços internos.",
                    "Banco de dados: armazena usuários, solicitações, aprovações e histórico.",
                    "Serviço de notificações: envia mensagens sobre alterações de status.",
                    "Provedor de identidade: realiza autenticação corporativa e emissão de tokens.",
                ),
            ),
            Section(
                "3. Integrações",
                (
                    "A autenticação é delegada ao provedor corporativo de identidade por protocolo "
                    "OIDC. A API valida emissor, audiência, assinatura e validade do token.",
                    "O serviço de notificações recebe eventos internos, como solicitação criada, "
                    "aprovação pendente e chamado concluído. Falhas temporárias são registradas "
                    "para reprocessamento controlado.",
                ),
            ),
            Section(
                "4. Modelo de dados conceitual",
                (),
                (
                    "Usuario: identificador, nome, e-mail corporativo, área e situação.",
                    "Solicitacao: identificador, categoria, descrição, solicitante, prioridade e status.",
                    "Aprovacao: solicitação, aprovador, decisão, comentário e data da decisão.",
                    "Historico: entidade, evento, usuário responsável e data/hora.",
                    "Anexo: solicitação, nome original, tipo, tamanho e referência de armazenamento.",
                ),
            ),
            Section(
                "5. API e convenções",
                (
                    "A API utiliza recursos REST e intercâmbio de dados em JSON. As respostas "
                    "devem utilizar códigos HTTP coerentes com o resultado da operação. Campos "
                    "de data e hora devem ser transmitidos em formato ISO 8601 com indicação de fuso.",
                    "Rotas internas exigem autenticação. Operações de alteração devem validar "
                    "permissões no servidor, independentemente dos controles apresentados na interface.",
                ),
                (
                    "GET /api/v1/requests: consulta solicitações conforme filtros autorizados.",
                    "POST /api/v1/requests: registra uma nova solicitação.",
                    "GET /api/v1/requests/{id}: consulta detalhes de uma solicitação.",
                    "PATCH /api/v1/requests/{id}: atualiza campos permitidos conforme o estado.",
                ),
            ),
            Section(
                "6. Segurança e dados",
                (
                    "Segredos de integração devem permanecer no gerenciador corporativo de segredos. "
                    "Não é permitido armazenar tokens, senhas ou chaves em repositórios de código.",
                    "Logs não devem registrar senhas, tokens completos ou conteúdo confidencial de "
                    "anexos. Identificadores de correlação devem permitir rastrear uma requisição "
                    "sem expor dados desnecessários.",
                ),
            ),
            Section(
                "7. Observabilidade e suporte",
                (
                    "A aplicação publica métricas de disponibilidade, latência e taxa de erro. "
                    "Logs estruturados devem incluir horário, ambiente, serviço, nível e identificador "
                    "de correlação.",
                    "Falhas de autenticação devem ser verificadas em conjunto com o provedor de "
                    "identidade. Erros de persistência devem ser correlacionados com a saúde do "
                    "banco e com o identificador da requisição.",
                ),
            ),
            Section(
                "8. Implantação e rollback",
                (
                    "A implantação ocorre inicialmente em ambiente de homologação. Após validação "
                    "funcional e aprovação da mudança, a versão é promovida para produção.",
                    "Cada versão deve possuir artefato identificável e registro de alterações. "
                    "Se houver falha crítica, a equipe responsável avalia o rollback para a última "
                    "versão estável e registra a ocorrência no sistema de mudanças.",
                ),
            ),
        ),
    ),
    Document(
        filename="regulamento_uso_recursos_ti.pdf",
        title="Regulamento de Uso dos Recursos de Tecnologia",
        document_type="Regulamento interno",
        code="REG-TI-001",
        version="1.1",
        owner="Gerência de Tecnologia",
        approver="Diretoria Administrativa",
        classification="Uso interno",
        published="08/11/2026",
        review="08/11/2027",
        purpose="Definir regras para utilização de equipamentos, redes, sistemas, softwares e serviços tecnológicos corporativos.",
        scope="Aplica-se a todos os usuários que utilizem recursos tecnológicos disponibilizados ou administrados pela Orbe.",
        sections=(
            Section(
                "Art. 1º — Disposições gerais",
                (
                    "Os recursos tecnológicos são disponibilizados para apoiar as atividades "
                    "institucionais. Seu uso deve observar este regulamento, as políticas internas "
                    "e as orientações das áreas responsáveis.",
                ),
            ),
            Section(
                "Art. 2º — Credenciais e autenticação",
                (
                    "As credenciais são pessoais e intransferíveis. O usuário deve manter sigilo "
                    "sobre senhas e fatores de autenticação e comunicar qualquer suspeita de uso "
                    "indevido.",
                ),
            ),
            Section(
                "Art. 3º — Equipamentos",
                (
                    "Equipamentos corporativos devem ser utilizados com cuidado, mantidos atualizados "
                    "e protegidos contra acesso físico não autorizado. A instalação de componentes "
                    "ou a alteração de configurações administrativas depende de autorização.",
                ),
            ),
            Section(
                "Art. 4º — Software e serviços externos",
                (
                    "Somente softwares licenciados e aprovados podem ser instalados em equipamentos "
                    "corporativos. Serviços externos de armazenamento, compartilhamento ou processamento "
                    "de dados dependem de avaliação prévia.",
                ),
            ),
            Section(
                "Art. 5º — Rede e acesso remoto",
                (
                    "O acesso remoto a recursos internos deve utilizar os mecanismos corporativos "
                    "de conexão segura e autenticação multifator. É vedado contornar controles de "
                    "rede ou utilizar equipamentos não autorizados para acessar ambientes restritos.",
                ),
            ),
            Section(
                "Art. 6º — Monitoramento e privacidade",
                (
                    "A organização poderá registrar eventos de segurança e uso dos recursos para "
                    "proteger seus ambientes, investigar incidentes e cumprir obrigações aplicáveis. "
                    "O tratamento deve observar finalidade, necessidade e controles de acesso.",
                ),
            ),
            Section(
                "Art. 7º — Comunicação de ocorrências",
                (
                    "Perda, dano, suspeita de comprometimento ou uso irregular deve ser comunicado "
                    "à Central de Serviços. Incidentes com possível exposição de informações devem "
                    "ser encaminhados também à Segurança da Informação.",
                ),
            ),
            Section(
                "Art. 8º — Disposições finais",
                (
                    "Casos não previstos serão avaliados pela Gerência de Tecnologia em conjunto "
                    "com as áreas competentes. Este regulamento entra em vigor na data de sua publicação.",
                ),
            ),
        ),
    ),
    Document(
        filename="tutorial_backup_arquivos.pdf",
        title="Tutorial de Backup e Recuperação de Arquivos",
        document_type="Tutorial operacional",
        code="TUT-TI-006",
        version="1.0",
        owner="Infraestrutura de TI",
        approver="Coordenação de Tecnologia",
        classification="Uso interno",
        published="20/11/2026",
        review="20/11/2027",
        purpose="Orientar usuários sobre armazenamento correto, verificação de sincronização e solicitação de recuperação de arquivos.",
        scope="Aplica-se aos colaboradores que utilizam o repositório corporativo de arquivos.",
        sections=(
            Section(
                "1. Antes de começar",
                (
                    "O backup corporativo protege arquivos armazenados nas pastas sincronizadas "
                    "e nos repositórios gerenciados. Arquivos mantidos apenas na área local do "
                    "computador podem não estar cobertos pela rotina.",
                    "Confirme que está conectado à conta corporativa e que o cliente de sincronização "
                    "apresenta estado atualizado.",
                ),
            ),
            Section(
                "2. Salvar arquivos no local correto",
                (),
                (
                    "Abra o explorador de arquivos e localize a pasta corporativa sincronizada.",
                    "Salve o documento na pasta da equipe ou do projeto correspondente.",
                    "Evite manter a única cópia em Downloads, Área de Trabalho ou mídia removível.",
                    "Aguarde a conclusão da sincronização antes de desligar o equipamento.",
                ),
            ),
            Section(
                "3. Verificar a sincronização",
                (
                    "O ícone de estado do cliente indica se os arquivos estão sincronizados, "
                    "pendentes ou com erro. Em caso de erro, abra o cliente e consulte a mensagem "
                    "apresentada.",
                    "Arquivos com nomes conflitantes podem gerar cópias adicionais. Antes de "
                    "excluir qualquer versão, compare datas e conteúdo e, se houver dúvida, "
                    "solicite orientação ao suporte.",
                ),
            ),
            Section(
                "4. Solicitar recuperação",
                (),
                (
                    "Acesse o Portal de Serviços.",
                    "Selecione Tecnologia da Informação e depois Recuperação de Arquivos.",
                    "Informe o caminho da pasta, nome do arquivo e período aproximado da última versão válida.",
                    "Descreva o motivo da recuperação e a urgência.",
                    "Acompanhe a solicitação pelo número de protocolo.",
                ),
            ),
            Section(
                "5. Prazos e limitações",
                (
                    "O atendimento padrão tem meta de até 2 dias úteis após o recebimento de "
                    "informações suficientes. Recuperações complexas podem exigir prazo adicional.",
                    "A disponibilidade de versões depende da política de retenção e do estado "
                    "do repositório. O backup não substitui a obrigação de armazenar documentos "
                    "nos locais corporativos indicados.",
                ),
            ),
            Section(
                "6. Problemas frequentes",
                (),
                (
                    "Sincronização pausada: retome a sincronização e confirme a conexão.",
                    "Sem espaço: remova arquivos desnecessários conforme orientação da equipe.",
                    "Acesso negado: solicite validação das permissões pelo gestor da pasta.",
                    "Arquivo ausente: não crie diversas cópias; abra chamado com os dados disponíveis.",
                ),
            ),
            Section(
                "7. Boas práticas",
                (
                    "Organize os arquivos por equipe e projeto, utilize nomes descritivos e evite "
                    "duplicações. Para documentos importantes, confirme se a pasta possui os "
                    "responsáveis e permissões adequados.",
                ),
            ),
        ),
    ),
    Document(
        filename="plano_resposta_incidentes.pdf",
        title="Plano de Resposta a Incidentes de Segurança",
        document_type="Plano operacional",
        code="PL-SEG-003",
        version="1.0",
        owner="Segurança da Informação",
        approver="Diretoria de Operações",
        classification="Confidencial",
        published="22/11/2026",
        review="22/05/2027",
        purpose="Padronizar o registro, a classificação, a contenção, a investigação e o encerramento de incidentes de segurança.",
        scope="Aplica-se a incidentes que afetem ativos, serviços, dados ou usuários da organização.",
        sections=(
            Section(
                "1. Conceitos e exemplos",
                (
                    "Incidente é um evento confirmado ou sob suspeita que comprometa ou possa "
                    "comprometer a confidencialidade, integridade ou disponibilidade de ativos "
                    "de informação.",
                ),
                (
                    "Conta corporativa com indício de comprometimento.",
                    "Mensagem maliciosa com interação do usuário.",
                    "Exposição acidental de arquivo restrito.",
                    "Perda ou roubo de equipamento corporativo.",
                    "Indisponibilidade suspeita de serviço crítico.",
                ),
            ),
            Section(
                "2. Registro inicial",
                (
                    "O registro deve ser realizado na Central de Serviços, categoria Segurança "
                    "da Informação. Informar o que ocorreu, quando foi percebido, sistema ou "
                    "equipamento envolvido e formas de contato.",
                    "O usuário deve preservar mensagens, identificadores e evidências disponíveis. "
                    "Não deve encaminhar conteúdo suspeito para terceiros nem tentar remover "
                    "arquivos ou programas por iniciativa própria.",
                ),
            ),
            Section(
                "3. Classificação e prioridade",
                (
                    "A equipe de Segurança classifica o incidente considerando impacto, abrangência, "
                    "sensibilidade dos dados, criticidade do serviço e possibilidade de propagação.",
                    "A prioridade pode ser revista durante o tratamento. A classificação inicial "
                    "não impede escalonamento quando surgirem novas evidências.",
                ),
                (
                    "Crítica: impacto amplo ou risco elevado a dados ou serviços essenciais.",
                    "Alta: impacto relevante em área ou serviço importante.",
                    "Média: impacto limitado, com alternativa operacional disponível.",
                    "Baixa: ocorrência isolada sem evidência de comprometimento significativo.",
                ),
            ),
            Section(
                "4. Contenção",
                (
                    "A contenção busca limitar danos sem destruir evidências. A equipe técnica "
                    "pode bloquear sessões, suspender credenciais, isolar equipamentos ou restringir "
                    "acessos, conforme avaliação e autorização aplicáveis.",
                    "Ações que afetem serviços críticos devem ser coordenadas com o responsável "
                    "operacional e registradas no histórico do incidente.",
                ),
            ),
            Section(
                "5. Investigação e erradicação",
                (
                    "A investigação reúne logs, registros de autenticação, alertas e relatos "
                    "relacionados. O acesso às evidências deve ser limitado aos profissionais "
                    "envolvidos no tratamento.",
                    "Após identificar a causa provável, a equipe remove o mecanismo de comprometimento, "
                    "corrige vulnerabilidades e valida se não há persistência conhecida.",
                ),
            ),
            Section(
                "6. Recuperação e encerramento",
                (
                    "A recuperação ocorre de forma controlada, com validação técnica e confirmação "
                    "do responsável pelo serviço. O encerramento deve registrar causa, impacto, "
                    "ações executadas, evidências preservadas e recomendações.",
                    "Quando aplicável, deve ser elaborado plano de ação com responsável e prazo "
                    "para evitar recorrência.",
                ),
            ),
            Section(
                "7. Comunicação e escalonamento",
                (
                    "A comunicação externa ou a clientes deve ser coordenada pelas áreas autorizadas. "
                    "Colaboradores não devem divulgar detalhes do incidente em canais públicos.",
                    "Incidentes com possível impacto legal, contratual ou sobre dados pessoais "
                    "devem ser escalonados às áreas competentes para avaliação.",
                ),
            ),
        ),
    ),
)


def safe_text(value: str) -> str:
    """Normaliza espaços sem remover acentos ou pontuação."""
    return re.sub(r"[ \t]+", " ", value).strip()


def add_page_chrome(page: pymupdf.Page, doc: Document, page_number: int) -> None:
    """Insere cabeçalho, rodapé e número de página."""
    width = page.rect.width
    page.draw_line((48, 42), (width - 48, 42), color=(0.72, 0.76, 0.80), width=0.6)
    page.insert_text(
        (48, 31), COMPANY_NAME, fontsize=8, fontname="helv", color=(0.30, 0.35, 0.40)
    )
    page.insert_text(
        (width - 180, 31),
        doc.code,
        fontsize=8,
        fontname="helv",
        color=(0.30, 0.35, 0.40),
    )
    page.draw_line(
        (48, page.rect.height - 42),
        (width - 48, page.rect.height - 42),
        color=(0.72, 0.76, 0.80),
        width=0.6,
    )
    page.insert_text(
        (48, page.rect.height - 27),
        f"{doc.classification} | {COMPANY_TAGLINE}",
        fontsize=7.5,
        fontname="helv",
        color=(0.40, 0.44, 0.48),
    )
    page.insert_text(
        (width - 90, page.rect.height - 27),
        f"Página {page_number}",
        fontsize=7.5,
        fontname="helv",
        color=(0.40, 0.44, 0.48),
    )


def new_content_page(
    pdf: pymupdf.Document, doc: Document, page_number: int
) -> pymupdf.Page:
    page = pdf.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    add_page_chrome(page, doc, page_number)
    return page


def _split_long_word(
    word: str,
    *,
    fontname: str,
    fontsize: float,
    max_width: float,
) -> list[str]:
    """Quebra palavras maiores que a largura útil da página por caractere."""
    parts: list[str] = []
    current = ""
    for char in word:
        candidate = f"{current}{char}"
        if (
            current
            and pymupdf.get_text_length(candidate, fontname=fontname, fontsize=fontsize)
            > max_width
        ):
            parts.append(current)
            current = char
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def _wrap_paragraph(
    paragraph: str,
    *,
    fontname: str,
    fontsize: float,
    max_width: float,
) -> list[str]:
    """Quebra um parágrafo em linhas que cabem na largura útil da página."""
    lines: list[str] = []
    current = ""
    for word in paragraph.split():
        if (
            pymupdf.get_text_length(word, fontname=fontname, fontsize=fontsize)
            > max_width
        ):
            if current:
                lines.append(current)
                current = ""
            parts = _split_long_word(
                word,
                fontname=fontname,
                fontsize=fontsize,
                max_width=max_width,
            )
            lines.extend(parts[:-1])
            current = parts[-1]
            continue

        candidate = f"{current} {word}".strip()
        if (
            pymupdf.get_text_length(candidate, fontname=fontname, fontsize=fontsize)
            <= max_width
        ):
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word

    if current:
        lines.append(current)
    return lines


def insert_block(
    pdf: pymupdf.Document,
    page: pymupdf.Page,
    text: str,
    y: float,
    *,
    fontsize: float = 10.0,
    lineheight: float = 1.45,
    color: tuple[float, float, float] = (0.16, 0.19, 0.23),
    bold: bool = False,
    page_number: int,
    doc: Document,
    gap_after: float = 10.0,
) -> tuple[pymupdf.Page, float, int]:
    """Insere um bloco de texto verificando o espaço real e paginando se necessário."""
    font = "hebo" if bold else "helv"
    normalized_text = safe_text(text)
    if not normalized_text:
        return page, y, page_number

    max_width = MARGIN_RIGHT - MARGIN_LEFT
    estimated_line_height = fontsize * lineheight

    for paragraph in normalized_text.split("\n"):
        if not paragraph.strip():
            y += gap_after * 0.5
            if y >= CONTENT_BOTTOM_Y:
                page_number += 1
                page = new_content_page(pdf, doc, page_number)
                y = CONTENT_TOP_Y
            continue

        lines = _wrap_paragraph(
            paragraph,
            fontname=font,
            fontsize=fontsize,
            max_width=max_width,
        )
        idx = 0
        while idx < len(lines):
            available_height = CONTENT_BOTTOM_Y - y
            if available_height < estimated_line_height:
                page_number += 1
                page = new_content_page(pdf, doc, page_number)
                y = CONTENT_TOP_Y
                available_height = CONTENT_BOTTOM_Y - y

            remaining = len(lines) - idx
            count = min(
                remaining,
                max(1, int(available_height // estimated_line_height)),
            )

            while True:
                rect = pymupdf.Rect(MARGIN_LEFT, y, MARGIN_RIGHT, CONTENT_BOTTOM_Y)
                chunk = "\n".join(lines[idx : idx + count])
                spare = page.insert_textbox(
                    rect,
                    chunk,
                    fontsize=fontsize,
                    fontname=font,
                    lineheight=lineheight,
                    color=color,
                    align=0,
                )
                if spare >= 0:
                    used_height = rect.height - spare
                    y += used_height
                    idx += count
                    break

                if count > 1:
                    count -= 1
                    continue

                if y > CONTENT_TOP_Y:
                    page_number += 1
                    page = new_content_page(pdf, doc, page_number)
                    y = CONTENT_TOP_Y
                    break

                raise RuntimeError(
                    f"Não foi possível ajustar o bloco de texto na página {page_number}."
                )

        y += gap_after

    return page, y, page_number


def _insert_cover_textbox(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    text: str,
    *,
    fontsize: float,
    fontname: str,
    lineheight: float,
    color: tuple[float, float, float],
) -> None:
    """Insere texto na capa garantindo que o conteúdo coube na área reservada."""
    spare = page.insert_textbox(
        rect,
        text,
        fontsize=fontsize,
        fontname=fontname,
        lineheight=lineheight,
        color=color,
    )
    if spare < 0:
        raise RuntimeError(f"Texto da capa excedeu o espaço disponível: {text[:40]!r}")


def add_cover(pdf: pymupdf.Document, doc: Document) -> None:
    page = pdf.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
    page.draw_rect(
        pymupdf.Rect(0, 0, PAGE_WIDTH, 12), color=None, fill=(0.08, 0.29, 0.43)
    )
    page.insert_text(
        (52, 92), COMPANY_NAME, fontsize=12, fontname="hebo", color=(0.08, 0.29, 0.43)
    )
    _insert_cover_textbox(
        page,
        pymupdf.Rect(52, 190, 540, 300),
        doc.title,
        fontsize=25,
        fontname="hebo",
        lineheight=1.2,
        color=(0.08, 0.18, 0.28),
    )
    page.insert_text(
        (52, 330),
        doc.document_type.upper(),
        fontsize=9,
        fontname="hebo",
        color=(0.10, 0.48, 0.58),
    )
    page.draw_line((52, 355), (540, 355), color=(0.70, 0.76, 0.80), width=1)
    metadata = (
        f"Código: {doc.code}\n"
        f"Versão: {doc.version}\n"
        f"Responsável: {doc.owner}\n"
        f"Aprovador: {doc.approver}\n"
        f"Classificação: {doc.classification}\n"
        f"Publicação: {doc.published}\n"
        f"Próxima revisão: {doc.review}"
    )
    _insert_cover_textbox(
        page,
        pymupdf.Rect(52, 385, 540, 560),
        metadata,
        fontsize=10.5,
        fontname="helv",
        lineheight=1.7,
        color=(0.20, 0.24, 0.28),
    )
    _insert_cover_textbox(
        page,
        pymupdf.Rect(52, 690, 540, 755),
        "DOCUMENTO FICTÍCIO — material elaborado exclusivamente "
        "para testes de processamento, indexação e recuperação de informações.",
        fontsize=8,
        fontname="heit",
        lineheight=1.4,
        color=(0.55, 0.20, 0.16),
    )
    page.insert_text(
        (52, 805),
        COMPANY_TAGLINE,
        fontsize=8,
        fontname="helv",
        color=(0.45, 0.49, 0.53),
    )


def add_document_control(pdf: pymupdf.Document, doc: Document, page_number: int) -> int:
    page = new_content_page(pdf, doc, page_number)
    y = CONTENT_TOP_Y
    page, y, page_number = insert_block(
        pdf,
        page,
        "CONTROLE DO DOCUMENTO",
        y,
        fontsize=15,
        lineheight=1.25,
        color=(0.08, 0.29, 0.43),
        bold=True,
        page_number=page_number,
        doc=doc,
        gap_after=16,
    )
    rows = [
        ("Objetivo", doc.purpose),
        ("Abrangência", doc.scope),
        ("Responsável pelo conteúdo", doc.owner),
        ("Aprovador", doc.approver),
        ("Periodicidade de revisão", "Anual ou quando houver mudança relevante."),
        ("Histórico da versão", f"Versão {doc.version} — {doc.revision_notes}"),
    ]
    for label, value in rows:
        page, y, page_number = insert_block(
            pdf,
            page,
            label.upper(),
            y,
            fontsize=9.5,
            lineheight=1.35,
            color=(0.08, 0.29, 0.43),
            bold=True,
            page_number=page_number,
            doc=doc,
            gap_after=4,
        )
        page, y, page_number = insert_block(
            pdf,
            page,
            value,
            y,
            fontsize=10,
            lineheight=1.45,
            color=(0.16, 0.19, 0.23),
            bold=False,
            page_number=page_number,
            doc=doc,
            gap_after=12,
        )
    return page_number


def add_section(
    pdf: pymupdf.Document, doc: Document, section: Section, page_number: int
) -> int:
    page = new_content_page(pdf, doc, page_number)
    y = CONTENT_TOP_Y
    page, y, page_number = insert_block(
        pdf,
        page,
        section.title,
        y,
        fontsize=14,
        lineheight=1.25,
        color=(0.08, 0.29, 0.43),
        bold=True,
        page_number=page_number,
        doc=doc,
        gap_after=14,
    )

    for paragraph in section.paragraphs:
        page, y, page_number = insert_block(
            pdf,
            page,
            paragraph,
            y,
            fontsize=10,
            lineheight=1.45,
            page_number=page_number,
            doc=doc,
            gap_after=10,
        )

    for bullet in section.bullets:
        page, y, page_number = insert_block(
            pdf,
            page,
            f"- {bullet}",
            y,
            fontsize=10,
            lineheight=1.45,
            page_number=page_number,
            doc=doc,
            gap_after=8,
        )

    for subsection in section.subsections:
        page, y, page_number = insert_block(
            pdf,
            page,
            subsection.title,
            y,
            fontsize=11,
            lineheight=1.3,
            color=(0.10, 0.30, 0.42),
            bold=True,
            page_number=page_number,
            doc=doc,
            gap_after=6,
        )
        for paragraph in subsection.paragraphs:
            page, y, page_number = insert_block(
                pdf,
                page,
                paragraph,
                y,
                fontsize=10,
                lineheight=1.45,
                page_number=page_number,
                doc=doc,
                gap_after=8,
            )
        for item in subsection.bullets:
            page, y, page_number = insert_block(
                pdf,
                page,
                f"- {item}",
                y,
                fontsize=10,
                lineheight=1.45,
                page_number=page_number,
                doc=doc,
                gap_after=6,
            )
        y += 4

    return page_number


def _validate_output_filename(filename: str) -> str:
    """Garante que o nome de saída seja apenas um nome de arquivo PDF válido."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Nome de arquivo de saída inválido: valor vazio.")

    candidate = Path(filename)
    if (
        candidate.is_absolute()
        or "/" in filename
        or "\\" in filename
        or candidate.name != filename
        or len(candidate.parts) != 1
        or filename in {".", ".."}
        or candidate.suffix.lower() != ".pdf"
    ):
        raise ValueError(
            f"Nome de arquivo de saída inválido (esperado apenas nome .pdf): "
            f"'{filename}'."
        )

    return filename


def create_pdf(output_path: Path, doc_spec: Document) -> Path:
    """Cria um PDF corporativo com capa, controle documental, seções e escrita atômica."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    pdf = pymupdf.open()
    try:
        pdf.set_metadata(
            {
                "title": doc_spec.title,
                "author": doc_spec.owner,
                "subject": f"{doc_spec.document_type} | {doc_spec.code}",
                "keywords": (
                    f"fictício, RAG, {doc_spec.document_type}, "
                    f"{doc_spec.code}, {COMPANY_NAME}"
                ),
                "creator": "Gerador de documentos fictícios — Assistente RAG",
                "producer": f"PyMuPDF {pymupdf.VersionBind}",
            }
        )
        add_cover(pdf, doc_spec)
        page_number = 2
        page_number = add_document_control(pdf, doc_spec, page_number)
        for section in doc_spec.sections:
            page_number += 1
            page_number = add_section(pdf, doc_spec, section, page_number)

        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)

        pdf.save(temp_path, garbage=4, deflate=True)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    finally:
        pdf.close()

    try:
        temp_path.replace(output_path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    return output_path


def generate_sample_pdfs(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    documents: Sequence[Document] = DOCUMENTS,
) -> list[Path]:
    """Gera os documentos selecionados e retorna os caminhos criados."""
    validated_names = [_validate_output_filename(doc.filename) for doc in documents]
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_dir = output_dir.resolve()

    generated: list[Path] = []
    for document, filename in zip(documents, validated_names, strict=True):
        target_path = (output_dir / filename).resolve()
        if target_path.parent != resolved_dir:
            raise ValueError(
                f"O arquivo '{filename}' resolve fora do diretório de saída."
            )
        path = create_pdf(output_dir / filename, document)
        generated.append(path)
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gera documentos corporativos fictícios para testes do Assistente RAG."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Diretório de saída (padrão: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Lista os documentos disponíveis sem gerar PDFs.",
    )
    args = parser.parse_args()

    if args.list:
        for document in DOCUMENTS:
            print(f"{document.code} | {document.document_type} | {document.filename}")
        return

    generated = generate_sample_pdfs(args.output_dir)
    print(f"{len(generated)} documentos PDF gerados em '{args.output_dir}':")
    for path in generated:
        print(f" - {path}")


if __name__ == "__main__":
    main()
